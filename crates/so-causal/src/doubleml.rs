//! Double/Debiased Machine Learning (Chernozhukov et al. 2018, *Econometrics Journal*):
//! PLR (single & multi-treatment, Partialling-Out & IV-type scores), PLIV, IRM (ATE & ATTE),
//! IIVM (LATE), Panel & Repeated Cross-Section DoubleML DiD (Sant'Anna & Zhao 2020),
//! Sample Selection under MAR (Bia, Huber & Lafférs 2023), repeated cross-fitting median
//! aggregation, cluster-grouped cross-fitting & clustered SEs, and simultaneous multiplier
//! bootstrap with uniform confidence bands & Romano–Wolf stepdown p-values.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SoRng, validate_finite_slice};
use so_infer::{CheckOutcome, Estimate, Rows, StageIdentity, UnverifiedAssumption, VerifiedCheck};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{
    ColPivQrSolver, LuSolver, Mat, MatRef, SvdSolver, col_ref_from_slice, col_to_vec, neumaier_sum,
    validate_finite_mat,
};
use so_reg::{Cr0Estimability, check_design_cr0_estimability};

use crate::utils::{
    build_folds, cross_fit_classifier, cross_fit_classifier_strict, cross_fit_regressor,
    cross_fit_subset_classifier, cross_fit_subset_regressor, median_in_place, normal_crit,
    normal_one_sided_crit, normal_two_sided_p, safe_gram_xtx, serde_mat, validate_alpha,
    validate_binary_slice, validate_propensity_clip, validate_vec_len, validate_x_and_y,
};

/// Unified configuration shared across all DoubleML models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Number of independent cross-fitting repetitions $S \ge 1$ aggregated via
    /// Chernozhukov et al. (2018) Eq. 3.10 median aggregation (default `1`).
    pub n_rep: usize,
    /// Symmetric propensity clipping margin in `(0, 0.5)` (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster identifiers (length `n`) enabling cluster-grouped cross-fitting
    /// and cluster-robust orthogonal score standard errors.
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            n_rep: 1,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlConfig {
    fn validate(&self, context: &str, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        if self.n_rep == 0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlConfig::n_rep must be >= 1, got 0"
            )));
        }
        validate_propensity_clip(context, self.propensity_clip)?;
        validate_alpha(context, self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len(&format!("{context} clusters"), cl.len(), n)?;
            let mut uniq = cl.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() < self.n_folds {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} distinct clusters"),
                    required: self.n_folds,
                    actual: uniq.len(),
                });
            }
        }
        Ok(())
    }
}

/// Fitted Double/Debiased Machine Learning result supporting single or multiple treatments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlResult {
    /// Point estimates $\hat{\theta} \in \mathbb{R}^{p_d}$ (median across `n_rep`).
    pub coef: Vec<f64>,
    /// Asymptotic Neyman-orthogonal standard errors $\widehat{\mathrm{SE}}(\hat{\theta})$.
    pub std_error: Vec<f64>,
    /// Asymptotic $t / z$-statistics $\hat{\theta}_k / \widehat{\mathrm{SE}}_k$.
    pub t_stat: Vec<f64>,
    /// Two-sided asymptotic $p$-values.
    pub p_value: Vec<f64>,
    /// Pointwise `(1 - alpha)` normal confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Joint asymptotic covariance matrix $\hat{V} \in \mathbb{R}^{p_d \times p_d}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Exact orthogonal score evaluations $\psi_k(W_i; \hat{\theta}, \hat{\eta})$ (shape `p_d x n`).
    pub psi: Vec<Vec<f64>>,
    /// Linear score Jacobian terms $\psi_{a,k}(W_i; \hat{\eta})$ (shape `p_d x n`).
    pub psi_a: Vec<Vec<f64>>,
    /// Linear score intercept terms $\psi_{b,k}(W_i; \hat{\eta})$ (shape `p_d x n`).
    pub psi_b: Vec<Vec<f64>>,
    /// Per-repetition point estimates (shape `n_rep x p_d`).
    pub all_rep_coefs: Vec<Vec<f64>>,
    /// Per-repetition standard errors (shape `n_rep x p_d`).
    pub all_rep_ses: Vec<Vec<f64>>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Number of cross-fitting repetitions $S$.
    pub n_rep: usize,
    /// Optional Chernozhukov et al. (2022) sensitivity components (length `p_d`) populated by
    /// supported models ([`DmlPlr`], [`DmlIrm`], [`DmlDid`], [`DmlApo`]).
    #[serde(default)]
    pub sensitivity_elements: Option<Vec<DmlSensitivityElements>>,
}

impl DmlResult {
    /// Convenience accessor for the scalar point estimate (`coef[0]`).
    #[must_use]
    pub fn estimate(&self) -> f64 {
        self.coef.first().copied().unwrap_or(0.0)
    }

    /// Convenience accessor for the scalar standard error (`std_error[0]`).
    #[must_use]
    pub fn se(&self) -> f64 {
        self.std_error.first().copied().unwrap_or(0.0)
    }

    /// Run simultaneous multiplier bootstrap directly on this fitted [`DmlResult`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid bootstrap parameters or degenerate scores.
    pub fn multiplier_bootstrap(
        &self,
        n_boot: usize,
        method: MultiplierBootMethod,
        alpha: f64,
        seed: u64,
    ) -> SoResult<MultiplierBootstrapResult> {
        multiplier_bootstrap(
            &self.coef,
            &self.psi,
            &self.psi_a,
            n_boot,
            method,
            alpha,
            seed,
        )
    }

    /// Compute Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022) omitted-variable
    /// sensitivity bounds for every target coordinate in this fitted [`DmlResult`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if this estimator does not populate
    /// sensitivity elements, or [`SoError`] on invalid sensitivity parameters.
    pub fn sensitivity_analysis(
        &self,
        config: &DmlSensitivityConfig,
    ) -> SoResult<Vec<DmlSensitivityResult>> {
        let Some(ref elems) = self.sensitivity_elements else {
            return Err(SoError::UnsupportedOperation(
                "sensitivity_analysis requires sensitivity_elements (populated by DmlPlr, DmlIrm, DmlDid, and DmlApo); call dml_sensitivity_bounds directly for custom elements"
                    .to_owned(),
            ));
        };
        validate_vec_len(
            "DmlResult::sensitivity_analysis elements",
            elems.len(),
            self.coef.len(),
        )?;
        let mut out = Vec::with_capacity(self.coef.len());
        for (((&theta, psi_k), psi_a_k), elem) in self
            .coef
            .iter()
            .zip(self.psi.iter())
            .zip(self.psi_a.iter())
            .zip(elems.iter())
        {
            out.push(dml_sensitivity_bounds(theta, psi_k, psi_a_k, elem, config)?);
        }
        Ok(out)
    }
}

struct SingleRepOutput {
    coef: Vec<f64>,
    std_error: Vec<f64>,
    vcov: Mat<f64>,
    psi: Vec<Vec<f64>>,
    psi_a: Vec<Vec<f64>>,
    psi_b: Vec<Vec<f64>>,
    sensitivity_elements: Option<Vec<DmlSensitivityElements>>,
}

/// Scale-free 1D Neyman-orthogonal score Jacobian validation (`|mean(psi_a)| > 1e-12 * rms(psi_a)`).
pub(crate) fn validate_dml_jacobian_1d(psi_a: &[f64], context: &str) -> SoResult<f64> {
    let n = psi_a.len();
    if n == 0 {
        return Err(SoError::SingularMatrix(format!(
            "{context}: orthogonal score Jacobian slice `psi_a` is empty"
        )));
    }
    let nf = n as f64;
    let j_mean = psi_a.iter().sum::<f64>() / nf;
    let psi_a_rms = so_linalg::l2_norm(psi_a) / nf.sqrt();
    if !j_mean.is_finite()
        || !psi_a_rms.is_finite()
        || psi_a_rms == 0.0
        || j_mean.abs() <= 1e-12 * psi_a_rms
    {
        return Err(SoError::SingularMatrix(format!(
            "{context}: orthogonal score Jacobian E[psi_a] = {j_mean:.3e} is numerically singular (rms={psi_a_rms:.3e})"
        )));
    }
    Ok(j_mean)
}

/// Column/row-equilibrated multi-treatment DML Jacobian inversion and solve.
///
/// Validates `svd.cond() < 1e12` on the equilibrated Jacobian before factoring with LU,
/// returning `(theta, J^{-1})` in the original coordinates.
pub(crate) fn validate_dml_jacobian_mat(
    j_mat: MatRef<'_, f64>,
    rhs: &[f64],
    row_rms: &[f64],
    col_rms: &[f64],
    context: &str,
) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let p = j_mat.nrows();
    if p == 0 || j_mat.ncols() != p || rhs.len() != p || row_rms.len() != p || col_rms.len() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} Jacobian"),
            expected: p,
            actual: rhs.len(),
        });
    }
    let mut r_scales = Vec::with_capacity(p);
    let mut c_scales = Vec::with_capacity(p);
    for (r, &rms_r) in row_rms.iter().enumerate().take(p) {
        if !rms_r.is_finite() || rms_r <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: residualized treatment instrument column {r} has zero variance"
            )));
        }
        r_scales.push(so_linalg::nearest_pow2_scale(rms_r));
    }
    for (c, &rms_c) in col_rms.iter().enumerate().take(p) {
        if !rms_c.is_finite() || rms_c <= 0.0 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: treatment column {c} has zero variance"
            )));
        }
        c_scales.push(so_linalg::nearest_pow2_scale(rms_c));
    }

    let j_eq = Mat::from_fn(p, p, |r, c| (j_mat[(r, c)] / r_scales[r]) / c_scales[c]);
    let svd = SvdSolver::factor_thin(j_eq.as_ref())?;
    let svals = svd.singular_values();
    let smax = svals[0];
    let smin = svals[p - 1];
    if !smax.is_finite() || !smin.is_finite() || smax <= 0.0 || smin <= (p as f64) * 1e-12 * smax {
        return Err(SoError::SingularMatrix(format!(
            "{context}: multi-treatment orthogonal score Jacobian is singular or ill-conditioned (smin={smin:.3e}, smax={smax:.3e})"
        )));
    }
    let lu = LuSolver::factor(j_eq.as_ref())?;
    let rhs_eq: Vec<f64> = rhs
        .iter()
        .zip(r_scales.iter())
        .map(|(&b, &sr)| b / sr)
        .collect();
    let theta_eq = col_to_vec(lu.solve(col_ref_from_slice(&rhs_eq))?.as_ref());
    let theta: Vec<f64> = theta_eq
        .iter()
        .zip(c_scales.iter())
        .map(|(&t, &sc)| t / sc)
        .collect();
    let inv_eq = lu.inverse()?;
    let j_inv = Mat::from_fn(p, p, |i, j| (inv_eq[(i, j)] / c_scales[i]) / r_scales[j]);
    Ok((theta, j_inv))
}

/// Solve a scalar linear Neyman-orthogonal score $\psi(W; \theta, \eta) = \psi_a \theta + \psi_b$.
fn solve_scalar_score(
    context: &str,
    psi_a: Vec<f64>,
    psi_b: Vec<f64>,
    clusters: Option<&[usize]>,
) -> SoResult<SingleRepOutput> {
    let n = psi_a.len();
    let nf = n as f64;
    let j_mean = validate_dml_jacobian_1d(&psi_a, context)?;
    let b_mean = psi_b.iter().sum::<f64>() / nf;
    let theta = -b_mean / j_mean;
    let psi: Vec<f64> = psi_a
        .iter()
        .zip(psi_b.iter())
        .map(|(&a, &b)| a * theta + b)
        .collect();

    let variance = match clusters {
        None => {
            let ratio = so_linalg::l2_norm(&psi) / nf / j_mean.abs();
            ratio * ratio
        }
        Some(cl) => {
            let (_, grouped) = so_linalg::group_sum_rows(col_ref_from_slice(&psi).as_mat(), cl)?;
            let g = grouped.nrows();
            if g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} clustered variance"),
                    required: 2,
                    actual: g,
                });
            }
            let gf = g as f64;
            let cl_ratio = so_linalg::frobenius_norm(grouped.as_ref())? / nf / j_mean.abs();
            (gf / (gf - 1.0)) * cl_ratio * cl_ratio
        }
    };

    let se = variance.max(0.0).sqrt();
    let mut vcov = Mat::<f64>::zeros(1, 1);
    vcov[(0, 0)] = variance.max(0.0);

    Ok(SingleRepOutput {
        coef: vec![theta],
        std_error: vec![se],
        vcov,
        psi: vec![psi],
        psi_a: vec![psi_a],
        psi_b: vec![psi_b],
        sensitivity_elements: None,
    })
}

/// Aggregate `S >= 1` repeated cross-fitting estimates using exact Chernozhukov et al. (2018)
/// Definition 3.3 / Eq. 3.10 median aggregation.
fn aggregate_dml_reps(reps: Vec<SingleRepOutput>, alpha: f64) -> SoResult<DmlResult> {
    let n_rep = reps.len();
    let Some(first) = reps.first() else {
        return Err(SoError::InvalidInput(
            "aggregate_dml_reps received zero repetitions".to_owned(),
        ));
    };
    let p_d = first.coef.len();
    let n_obs = first.psi.first().map_or(0, Vec::len);

    let all_rep_coefs: Vec<Vec<f64>> = reps.iter().map(|r| r.coef.clone()).collect();
    let all_rep_ses: Vec<Vec<f64>> = reps.iter().map(|r| r.std_error.clone()).collect();

    let (coef, std_error, rep_idx) = if n_rep == 1 {
        (first.coef.clone(), first.std_error.clone(), 0usize)
    } else {
        let mut med_coef = Vec::with_capacity(p_d);
        let mut med_se = Vec::with_capacity(p_d);
        for k in 0..p_d {
            let mut vals: Vec<f64> = all_rep_coefs.iter().map(|c| c[k]).collect();
            let c_med = median_in_place(&mut vals);
            let mut adj_vars: Vec<f64> = (0..n_rep)
                .map(|r| {
                    let se_r = all_rep_ses[r][k];
                    let diff = all_rep_coefs[r][k] - c_med;
                    se_r * se_r + diff * diff
                })
                .collect();
            let var_med = median_in_place(&mut adj_vars).max(0.0);
            med_coef.push(c_med);
            med_se.push(var_med.sqrt());
        }

        // Select representative repetition closest to the median vector.
        let mut best_r = 0usize;
        let mut best_dist = f64::INFINITY;
        for (r, c_r) in all_rep_coefs.iter().enumerate() {
            let d: f64 = c_r
                .iter()
                .zip(med_coef.iter())
                .map(|(&a, &b)| (a - b).powi(2))
                .sum();
            if d < best_dist {
                best_dist = d;
                best_r = r;
            }
        }
        (med_coef, med_se, best_r)
    };

    let rep = &reps[rep_idx];
    let mut vcov = rep.vcov.clone();
    if n_rep > 1 {
        // Rescale representative covariance matrix so diagonal matches exact median SEs.
        let scales: Vec<f64> = (0..p_d)
            .map(|k| {
                let old_se = rep.std_error[k];
                if old_se > 0.0 && (std_error[k] / old_se).is_finite() {
                    std_error[k] / old_se
                } else {
                    1.0
                }
            })
            .collect();
        for i in 0..p_d {
            for j in 0..p_d {
                vcov[(i, j)] *= scales[i] * scales[j];
            }
            vcov[(i, i)] = std_error[i] * std_error[i];
        }
    }

    let crit = normal_crit(alpha);
    let mut t_stat = Vec::with_capacity(p_d);
    let mut p_value = Vec::with_capacity(p_d);
    let mut conf_int = Vec::with_capacity(p_d);

    for (&c, &se) in coef.iter().zip(std_error.iter()) {
        let stat = if se > 0.0 {
            c / se
        } else if c == 0.0 {
            0.0
        } else {
            f64::INFINITY * c.signum()
        };
        let pval = normal_two_sided_p(stat);
        let half = crit * se;
        t_stat.push(stat);
        p_value.push(pval);
        conf_int.push(ConfInt::new(c - half, c + half, 1.0 - alpha)?);
    }

    Ok(DmlResult {
        coef,
        std_error,
        t_stat,
        p_value,
        conf_int,
        vcov,
        psi: rep.psi.clone(),
        psi_a: rep.psi_a.clone(),
        psi_b: rep.psi_b.clone(),
        all_rep_coefs,
        all_rep_ses,
        n_obs,
        n_rep,
        sensitivity_elements: rep.sensitivity_elements.clone(),
    })
}

// ============================================================================
// 1. DmlPlr (Partially Linear Regression — Single & Multi-Treatment)
// ============================================================================

/// Orthogonal score specification for [`DmlPlr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlrScore {
    /// Robinson (1988) partialling-out orthogonal score:
    /// $\psi(W; \theta, \eta) = (D - m(X)) \bigl(Y - \ell(X) - (D - m(X))^\top \theta\bigr)$.
    #[default]
    PartiallingOut,
    /// Neyman-orthogonal IV-type score:
    /// $\psi(W; \theta, \eta) = (D - m(X)) \bigl(Y - g(X) - D^\top \theta\bigr)$.
    IvType,
}

/// DoubleML Partially Linear Regression (PLR) estimator supporting single or multiple
/// continuous/binary treatments $D \in \mathbb{R}^{n \times p_d}$.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPlr;

type PlrJacobianSystem = (Mat<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

type SharedRegressorTarget<'a> = (&'a [f64], &'a dyn RegressorFactory, u64);

/// Extract selected rows of `x` into a column-major [`Mat<f64>`] using contiguous slice
/// fast paths (tiled sequential reads on C-contiguous row-major inputs).
fn subset_mat_fast(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let n_src = x.nrows();
    let n_sub = rows.len();
    let p = x.ncols();
    if n_sub == 0 || p == 0 || n_src == 0 {
        return Mat::<f64>::zeros(n_sub, p);
    }
    let mut out = Mat::<f64>::zeros(n_sub, p);
    if let Some(dst) = out.try_as_col_major_slice_mut() {
        if let Some(src_col) = x.try_as_col_major_slice() {
            for (s_col, d_col) in src_col.chunks_exact(n_src).zip(dst.chunks_exact_mut(n_sub)) {
                for (d_slot, &r) in d_col.iter_mut().zip(rows.iter()) {
                    *d_slot = s_col[r];
                }
            }
            return out;
        }
        if let Some(src_row) = x.try_as_row_major_slice() {
            const COL_TILE: usize = 32;
            let mut j0 = 0usize;
            while j0 < p {
                let j1 = (j0 + COL_TILE).min(p);
                for (i_dst, &r) in rows.iter().enumerate() {
                    let s_row = &src_row[r * p..(r + 1) * p];
                    for (offset, &val) in s_row[j0..j1].iter().enumerate() {
                        dst[(j0 + offset) * n_sub + i_dst] = val;
                    }
                }
                j0 = j1;
            }
            return out;
        }
    }
    Mat::from_fn(n_sub, p, |i, j| x[(rows[i], j)])
}

/// Cross-fit multiple regression targets sharing identical `folds` and `x` design matrix.
///
/// Builds `x_tr` and `x_val` once per fold (eliminating redundant $(1 + p_d)\times$ copies)
/// and dispatches target fits within each fold via Rayon work-stealing, preserving exact
/// per-target, per-fold RNG seeds and bit-identical determinism across thread counts.
fn cross_fit_shared_regressors(
    x: MatRef<'_, f64>,
    folds: &[Vec<usize>],
    targets: &[SharedRegressorTarget<'_>],
) -> SoResult<Vec<Vec<f64>>> {
    let n = x.nrows();
    let n_folds = folds.len();
    let n_targets = targets.len();
    if n_targets == 0 {
        return Ok(Vec::new());
    }

    let per_target_seeds: Vec<Vec<u64>> = targets
        .iter()
        .map(|&(_, _, seed)| {
            SoRng::seed(seed)
                .split_streams(n_folds)
                .into_iter()
                .map(|rng| rng.seed_value())
                .collect()
        })
        .collect();

    let fold_results: Vec<SoResult<Vec<Vec<f64>>>> = (0..n_folds)
        .into_par_iter()
        .map(|fold_idx| {
            let val_rows = &folds[fold_idx];
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
            if train_rows.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "cross-fitting regressor training fold".to_owned(),
                    required: 2,
                    actual: train_rows.len(),
                });
            }
            let x_tr = subset_mat_fast(x, &train_rows);
            let x_val = subset_mat_fast(x, val_rows);

            let fit_one = |t_idx: usize| -> SoResult<Vec<f64>> {
                let (y_full, learner, _) = targets[t_idx];
                let y_tr: Vec<f64> = train_rows.iter().map(|&i| y_full[i]).collect();
                let fitted = learner.fit(
                    x_tr.as_ref(),
                    &y_tr,
                    None,
                    per_target_seeds[t_idx][fold_idx],
                )?;
                fitted.predict(x_val.as_ref())
            };

            if n_targets == 2 {
                let (r0, r1) = rayon::join(|| fit_one(0), || fit_one(1));
                Ok(vec![r0?, r1?])
            } else {
                let target_res: Vec<SoResult<Vec<f64>>> =
                    (0..n_targets).into_par_iter().map(fit_one).collect();
                let mut fold_preds = Vec::with_capacity(n_targets);
                for res in target_res {
                    fold_preds.push(res?);
                }
                Ok(fold_preds)
            }
        })
        .collect();

    let mut outs = vec![vec![0.0_f64; n]; n_targets];
    for (res, val_rows) in fold_results.into_iter().zip(folds.iter()) {
        let fold_preds = res?;
        for (out_t, preds_t) in outs.iter_mut().zip(fold_preds) {
            if preds_t.len() != val_rows.len() {
                return Err(SoError::DimensionMismatch {
                    context: "cross-fitting regressor predict".to_owned(),
                    expected: val_rows.len(),
                    actual: preds_t.len(),
                });
            }
            for (&row_idx, val) in val_rows.iter().zip(preds_t) {
                out_t[row_idx] = val;
            }
        }
    }
    Ok(outs)
}

fn extract_matrix_cols(mat: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let n = mat.nrows();
    let p = mat.ncols();
    (0..p)
        .map(|k| {
            if let Ok(col) = mat.col(k)
                && let Some(slice) = col.try_as_col_major_slice()
            {
                slice.to_vec()
            } else {
                (0..n).map(|i| mat[(i, k)]).collect()
            }
        })
        .collect()
}

fn assemble_plr_jacobian(
    y_rhs: &[f64],
    v_cols: &[Vec<f64>],
    a_cols: &[Vec<f64>],
) -> SoResult<PlrJacobianSystem> {
    let nf = y_rhs.len() as f64;
    let sqrt_nf = nf.sqrt();
    let p_d = v_cols.len();
    let mut j_mat = Mat::<f64>::zeros(p_d, p_d);
    let mut rhs = vec![0.0_f64; p_d];
    let row_rms: Vec<f64> = v_cols
        .iter()
        .map(|col| so_linalg::l2_norm(col) / sqrt_nf)
        .collect();
    let col_rms: Vec<f64> = a_cols
        .iter()
        .map(|col| so_linalg::l2_norm(col) / sqrt_nf)
        .collect();

    for r in 0..p_d {
        rhs[r] = -so_linalg::compensated_dot(&v_cols[r], y_rhs)? / nf;
        for (c_idx, a_col) in a_cols.iter().enumerate() {
            j_mat[(r, c_idx)] = -so_linalg::compensated_dot(&v_cols[r], a_col)? / nf;
        }
    }

    Ok((j_mat, rhs, row_rms, col_rms))
}

fn solve_plr_jacobian(
    y_rhs: &[f64],
    v_cols: &[Vec<f64>],
    a_cols: &[Vec<f64>],
    context: &str,
) -> SoResult<(Vec<f64>, Mat<f64>)> {
    let (j_mat, rhs, row_rms, col_rms) = assemble_plr_jacobian(y_rhs, v_cols, a_cols)?;
    validate_dml_jacobian_mat(j_mat.as_ref(), &rhs, &row_rms, &col_rms, context)
}

fn solve_plr_system(
    y_tilde: &[f64],
    v_cols: &[Vec<f64>],
    a_cols: &[Vec<f64>],
    clusters: Option<&[usize]>,
) -> SoResult<SingleRepOutput> {
    let n = y_tilde.len();
    let p_d = v_cols.len();
    if p_d == 1 {
        let v = &v_cols[0];
        let a = &a_cols[0];
        let psi_a: Vec<f64> = v.iter().zip(a.iter()).map(|(&vi, &ai)| -vi * ai).collect();
        let psi_b: Vec<f64> = v
            .iter()
            .zip(y_tilde.iter())
            .map(|(&vi, &yi)| vi * yi)
            .collect();
        let mut out = solve_scalar_score("DmlPlr", psi_a, psi_b, clusters)?;
        let theta = out.coef[0];
        let u_resid: Vec<f64> = y_tilde
            .iter()
            .zip(a.iter())
            .map(|(&yi, &ai)| yi - ai * theta)
            .collect();
        let v_rms = so_linalg::l2_norm(v) / (n as f64).sqrt();
        let v_sq_mean = v_rms * v_rms;
        if v_sq_mean > 0.0 && (1.0 / v_sq_mean).is_finite() {
            let nu2 = 1.0 / v_sq_mean;
            let riesz_rep: Vec<f64> = v.iter().map(|&vi| vi * nu2).collect();
            out.sensitivity_elements = Some(vec![sensitivity_for_plr(&u_resid, riesz_rep, nu2)]);
        }
        return Ok(out);
    }

    let nf = n as f64;
    let sqrt_nf = nf.sqrt();
    let (theta, j_inv) = solve_plr_jacobian(y_tilde, v_cols, a_cols, "DmlPlr")?;

    // Score rows psi_raw[i][k] = v_{ik} * (y_tilde_i - sum_l a_{il} * theta_l).
    let a_mat = Mat::from_fn(n, p_d, |i, l| a_cols[l][i]);
    let a_theta = so_linalg::mat_vec_mul(a_mat.as_ref(), &theta)?;
    let resids: Vec<f64> = y_tilde
        .iter()
        .zip(a_theta.iter())
        .map(|(&yi, &lin)| yi - lin)
        .collect();
    let psi_raw = Mat::from_fn(n, p_d, |i, k| v_cols[k][i] * resids[i]);

    let mut meat = if let Some(cl) = clusters {
        let (_, grouped) = so_linalg::group_sum_rows(psi_raw.as_ref(), cl)?;
        let g = grouped.nrows();
        if g < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlPlr multi-treatment clustered variance".into(),
                required: 2,
                actual: g,
            });
        }
        let gf = g as f64;
        let mut m = safe_gram_xtx(grouped.as_ref())?;
        so_linalg::mat_scal_in_place(gf / (gf - 1.0), m.as_mut())?;
        m
    } else {
        safe_gram_xtx(psi_raw.as_ref())?
    };
    let tmp = so_linalg::mat_mul(j_inv.as_ref(), meat.as_ref())?;
    so_linalg::mat_mul_into(0., &mut meat, tmp.as_ref(), j_inv.as_ref().transpose())?;
    let mut vcov = meat;
    so_linalg::mat_scal_in_place(1.0 / (nf * nf), vcov.as_mut())?;
    so_linalg::symmetrize(&mut vcov)?;
    let std_error: Vec<f64> = (0..p_d).map(|k| vcov[(k, k)].max(0.0).sqrt()).collect();

    // Linearized influence representation matching exact joint Vcov & multiplier bootstrap:
    // psi_eff[k][i] = -(J^{-1} psi_raw[i])_k, psi_a_eff[k][i] = -1.0, psi_b_eff[k][i] = theta_k + psi_eff[k][i].
    let psi_trans = so_linalg::mat_mul_t(j_inv.as_ref(), psi_raw.as_ref())?;
    let mut psi_eff = vec![vec![0.0_f64; n]; p_d];
    let psi_a_eff = vec![vec![-1.0_f64; n]; p_d];
    let mut psi_b_eff = vec![vec![0.0_f64; n]; p_d];
    for k in 0..p_d {
        let th_k = theta[k];
        for i in 0..n {
            let u_k = -psi_trans[(k, i)];
            psi_eff[k][i] = u_k;
            psi_b_eff[k][i] = th_k + u_k;
        }
    }

    let v_mat = Mat::from_fn(n, p_d, |i, l| v_cols[l][i]);
    let riesz_mat = so_linalg::mat_mul_t(j_inv.as_ref(), v_mat.as_ref())?;
    let mut sens_elements = Vec::with_capacity(p_d);
    for k in 0..p_d {
        let riesz_k: Vec<f64> = (0..n).map(|i| -riesz_mat[(k, i)]).collect();
        let alpha_rms = so_linalg::l2_norm(&riesz_k) / sqrt_nf;
        sens_elements.push(sensitivity_for_plr(&resids, riesz_k, alpha_rms * alpha_rms));
    }

    Ok(SingleRepOutput {
        coef: theta,
        std_error,
        vcov,
        psi: psi_eff,
        psi_a: psi_a_eff,
        psi_b: psi_b_eff,
        sensitivity_elements: Some(sens_elements),
    })
}

struct ResolvedDmlClusters {
    eff_clusters: Option<Vec<usize>>,
    sample_clusters: Option<Vec<usize>>,
    g_active: Option<usize>,
}

/// Resolve effective cross-fitting clusters for composable `so-infer` DML estimation.
///
/// When `rows` carries cluster labels from its root [`so_infer::Sample`]:
/// - Requires at least `config.n_folds` active distinct root clusters.
/// - Automatically groups cross-fitting folds by `rows.cluster_codes()` when `config.clusters`
///   is `None`.
/// - Rejects any explicit `config.clusters` that splits a root `Sample` cluster across multiple
///   cross-fitting groups (Chiang, Kato, Ma & Sasaki 2022).
fn resolve_dml_clusters_for_rows(
    rows: &Rows,
    config: &DmlConfig,
    context: &str,
) -> SoResult<ResolvedDmlClusters> {
    let n = rows.len();
    let Some(code_iter) = rows.cluster_codes() else {
        return Ok(ResolvedDmlClusters {
            eff_clusters: config.clusters.clone(),
            sample_clusters: None,
            g_active: None,
        });
    };

    let sample_clusters: Vec<usize> = code_iter.collect();
    if sample_clusters.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} sample cluster codes"),
            expected: n,
            actual: sample_clusters.len(),
        });
    }

    let mut uniq_sample: Vec<usize> = sample_clusters.clone();
    uniq_sample.sort_unstable();
    uniq_sample.dedup();
    let g_active = uniq_sample.len();
    if g_active < config.n_folds {
        return Err(SoError::InsufficientObservations {
            context: "cluster-grouped DML cross-fitting (active clusters < n_folds)".to_owned(),
            required: config.n_folds,
            actual: g_active,
        });
    }

    let eff_clusters = if let Some(ref user_cl) = config.clusters {
        validate_vec_len(&format!("{context} clusters"), user_cl.len(), n)?;
        let mut sample_to_user: HashMap<usize, usize> = HashMap::with_capacity(g_active);
        for (&sc, &uc) in sample_clusters.iter().zip(user_cl.iter()) {
            match sample_to_user.get(&sc) {
                Some(&prev) if prev != uc => {
                    return Err(SoError::InvalidInput(
                        "DmlConfig::clusters splits root Sample clusters; cross-fitting folds must not split Sample clusters"
                            .to_owned(),
                    ));
                }
                Some(_) => {}
                None => {
                    sample_to_user.insert(sc, uc);
                }
            }
        }
        user_cl.clone()
    } else {
        sample_clusters.clone()
    };

    Ok(ResolvedDmlClusters {
        eff_clusters: Some(eff_clusters),
        sample_clusters: Some(sample_clusters),
        g_active: Some(g_active),
    })
}

/// Defense-in-depth $O(n)$ verification that `folds` partitions `0..n` completely and never
/// splits any active root `Sample` cluster across distinct evaluation folds.
fn verify_folds_respect_sample_clusters(
    folds: &[Vec<usize>],
    n: usize,
    sample_clusters: Option<&[usize]>,
) -> SoResult<()> {
    let mut row_to_fold = vec![usize::MAX; n];
    for (fold_id, fold_rows) in folds.iter().enumerate() {
        for &idx in fold_rows {
            if idx >= n || row_to_fold[idx] != usize::MAX {
                return Err(SoError::InvalidInput(
                    "DML cross-fitting folds do not form a valid partition of rows".to_owned(),
                ));
            }
            row_to_fold[idx] = fold_id;
        }
    }
    if row_to_fold.contains(&usize::MAX) {
        return Err(SoError::InvalidInput(
            "DML cross-fitting folds left unassigned observations".to_owned(),
        ));
    }
    if let Some(sc) = sample_clusters {
        let mut cluster_fold: HashMap<usize, usize> = HashMap::new();
        for (&cl, &fid) in sc.iter().zip(row_to_fold.iter()) {
            match cluster_fold.get(&cl) {
                Some(&prev) if prev != fid => {
                    return Err(SoError::InvalidInput(
                        "DML cross-fitting folds split a root Sample cluster across train/eval folds"
                            .to_owned(),
                    ));
                }
                Some(_) => {}
                None => {
                    cluster_fold.insert(cl, fid);
                }
            }
        }
    }
    Ok(())
}

/// Shared DML `UnverifiedAssumption` disclosures attached to `DmlPlr` and `DmlIrm` leaves.
fn dml_unverified_assumptions() -> Vec<UnverifiedAssumption> {
    vec![
        UnverifiedAssumption {
            code: "dml_conditional_unconfoundedness".to_owned(),
            domain_scope: "causal_identification".to_owned(),
            statement: "Conditional unconfoundedness / valid identification holds given observed controls X (no unmeasured confounders between treatment D and potential outcomes; SUTVA / no interference across sampling units or clusters).".to_owned(),
        },
        UnverifiedAssumption {
            code: "dml_nuisance_convergence_rate".to_owned(),
            domain_scope: "semiparametric_dml".to_owned(),
            statement: "Cross-fitted nuisance estimators converge in L2 norm fast enough that the product/quadratic remainder is o_p(n^{-1/2}) (sufficient condition: ||eta_hat - eta_0||_2 = o_p(n^{-1/4}), or o_p(G^{-1/4}) under cluster dependence).".to_owned(),
        },
    ]
}

/// Column-equilibrate a design matrix by exact power-of-two 2-norms and run
/// `so_reg::check_design_cr0_estimability` across `target_cols`.
fn check_matrix_loco_cr0(
    context: &str,
    x: MatRef<'_, f64>,
    root_n_clusters: usize,
    sample_codes: &[usize],
    target_cols: &[usize],
) -> SoResult<Vec<Cr0Estimability>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut scales = Vec::with_capacity(p);
    for j in 0..p {
        let col = x.col(j).map_err(so_linalg::map_error)?;
        let col_norm = so_linalg::frobenius_norm(col)?;
        if !col_norm.is_finite() || col_norm == 0.0 {
            return Ok(target_cols
                .iter()
                .map(|&col| {
                    Cr0Estimability::StructuralDependence(format!(
                        "{context}: column {col} is identically zero"
                    ))
                })
                .collect());
        }
        scales.push(so_linalg::exact_pow2_scale(col_norm));
    }
    let x_eq = Mat::from_fn(n, p, |i, j| x[(i, j)] / scales[j]);
    let qr = ColPivQrSolver::factor(x_eq.as_ref(), None)?;
    if qr.rank() < p {
        // Rank-deficient design (e.g., constant or collinear treatment): mark affected targets.
        let svd = SvdSolver::factor_thin(x_eq.as_ref())?;
        let rank = svd.rank(Some((n.max(p) as f64) * 1e-12))?;
        let v_mat = svd.v();
        let mut out = Vec::with_capacity(target_cols.len());
        for &col in target_cols {
            let null_dist = if rank < v_mat.ncols() {
                so_linalg::frobenius_norm(
                    v_mat
                        .submatrix(col, rank, 1, v_mat.ncols() - rank)
                        .map_err(so_linalg::map_error)?,
                )?
            } else {
                0.0
            };
            if null_dist >= 1e-6 {
                out.push(Cr0Estimability::StructuralDependence(format!(
                    "{context}: column {col} is rank-deficient in the treatment design"
                )));
            } else {
                out.push(Cr0Estimability::Estimable);
            }
        }
        return Ok(out);
    }
    let hat_diag = qr.hat_diag()?;
    check_design_cr0_estimability(
        context,
        x,
        &hat_diag,
        root_n_clusters,
        sample_codes,
        target_cols,
        true,
    )
}

/// Direction-wise leave-one-cluster-out `CR0` identifiability check for [`DmlPlr::estimate_all`].
///
/// Enforces BOTH:
/// 1. Raw treatment LOCO variation on `[1, D]` across `1..=p_d` (catching single-cluster or
///    LOCO-collinear treatments even when cross-fitting leaks nonzero residuals onto other clusters),
/// 2. Cross-fitted LOCO Jacobian $J_{(-g)}$ nonsingularity (`v_tilde` QR for `PartiallingOut`;
///    $O(n p_d^2)$ per-cluster $J_g$ accumulation + $\|J_{\text{eq}}^{-1} J_{g,\text{eq}}\|_F \ge 1 - 10^{-6}$
///    pre-screen + exact `LuSolver`/`SvdSolver` verification on $J_{\text{eq}} - J_{g,\text{eq}}$
///    for `IvType`).
fn check_dml_plr_loco_cr0(
    rows: &Rows,
    d: MatRef<'_, f64>,
    v_cols: &[Vec<f64>],
    d_cols: &[Vec<f64>],
    score: PlrScore,
    resolved_cl: &ResolvedDmlClusters,
) -> SoResult<Vec<Cr0Estimability>> {
    let p_d = d.ncols();
    let Some(root_n_clusters) = rows.root_n_clusters() else {
        return Ok(vec![Cr0Estimability::Estimable; p_d]);
    };
    let Some(sample_codes) = resolved_cl.sample_clusters.as_deref() else {
        return Ok(vec![Cr0Estimability::Estimable; p_d]);
    };
    let g_active = resolved_cl.g_active.unwrap_or(0);
    if g_active < 2 {
        return Ok(vec![Cr0Estimability::Estimable; p_d]);
    }
    let n = d.nrows();

    // 1. Raw treatment LOCO variation check on [1, D] for treatment columns 1..=p_d.
    let x_d_aug = Mat::from_fn(n, 1 + p_d, |i, j| if j == 0 { 1.0 } else { d[(i, j - 1)] });
    let d_targets: Vec<usize> = (1..=p_d).collect();
    let mut outcomes = check_matrix_loco_cr0(
        "DmlPlr::estimate_all (treatment design)",
        x_d_aug.as_ref(),
        root_n_clusters,
        sample_codes,
        &d_targets,
    )?;

    // 2. Cross-fitted LOCO Jacobian J_{(-g)} check.
    let jac_outcomes: Vec<Cr0Estimability> = match score {
        PlrScore::PartiallingOut => {
            let v_mat = Mat::from_fn(n, p_d, |i, j| v_cols[j][i]);
            let v_targets: Vec<usize> = (0..p_d).collect();
            check_matrix_loco_cr0(
                "DmlPlr::estimate_all (orthogonalized v_tilde)",
                v_mat.as_ref(),
                root_n_clusters,
                sample_codes,
                &v_targets,
            )?
        }
        PlrScore::IvType => {
            let nf = n as f64;
            let sqrt_nf = nf.sqrt();
            let col_rms = |cols: &[Vec<f64>]| -> Vec<f64> {
                cols.iter()
                    .map(|col| {
                        let rms = so_linalg::l2_norm(col) / sqrt_nf;
                        if rms > 0.0 && rms.is_finite() {
                            rms
                        } else {
                            1.0
                        }
                    })
                    .collect()
            };
            let row_rms = col_rms(v_cols);
            let col_rms_d = col_rms(d_cols);

            let mut uniq: Vec<usize> = sample_codes.to_vec();
            uniq.sort_unstable();
            uniq.dedup();
            let mut root_to_local = vec![usize::MAX; root_n_clusters];
            for (loc, &rc) in uniq.iter().enumerate() {
                root_to_local[rc] = loc;
            }

            // Accumulate equilibrated J_eq and per-cluster J_{g, eq} in one O(n p_d^2) pass.
            let mut j_g_eq: Vec<Mat<f64>> =
                (0..g_active).map(|_| Mat::<f64>::zeros(p_d, p_d)).collect();
            for (i, &rc) in sample_codes.iter().enumerate() {
                let g = root_to_local[rc];
                let mat = &mut j_g_eq[g];
                for r in 0..p_d {
                    let vr = v_cols[r][i] / row_rms[r];
                    for c in 0..p_d {
                        let dc = d_cols[c][i] / col_rms_d[c];
                        mat[(r, c)] -= (vr * dc) / nf;
                    }
                }
            }
            let mut j_eq = Mat::<f64>::zeros(p_d, p_d);
            for mat in &j_g_eq {
                so_linalg::mat_axpy_in_place(1.0, mat.as_ref(), j_eq.as_mut())?;
            }

            let j_eq_inv = match LuSolver::factor(j_eq.as_ref()).and_then(|lu| lu.inverse()) {
                Ok(inv) if so_linalg::validate_finite_mat("inv", inv.as_ref()).is_ok() => inv,
                _ => {
                    return Ok(vec![
                        Cr0Estimability::NumericalUncertainty(
                            "DmlPlr::estimate_all (IvType): failed to invert full-sample equilibrated Jacobian for LOCO CR0 check"
                                .to_owned(),
                        );
                        p_d
                    ]);
                }
            };

            let mut iv_outcomes = vec![Cr0Estimability::Estimable; p_d];
            let mut projected = Mat::zeros(p_d, p_d);
            for jg in &j_g_eq {
                if iv_outcomes
                    .iter()
                    .all(|o| matches!(o, Cr0Estimability::StructuralDependence(_)))
                {
                    break;
                }
                // Submultiplicative necessary pre-screen: ||J_eq^{-1} J_{g, eq}||_F >= 1 - 1e-6.
                // A failed screen cannot establish estimability. Fall through to the exact check.
                if so_linalg::mat_mul_into(0., &mut projected, j_eq_inv.as_ref(), jg.as_ref())
                    .is_ok()
                    && let Ok(frob) = so_linalg::frobenius_norm(projected.as_ref())
                    && frob < 1.0 - 1e-6
                {
                    continue;
                }

                // Exact LOCO Jacobian verification on J_{eq, (-g)} = J_eq - J_{g, eq}.
                let j_mg = so_linalg::mat_sub(j_eq.as_ref(), jg.as_ref())?;
                if p_d == 1 {
                    let full_abs = j_eq[(0, 0)].abs();
                    let mg_abs = j_mg[(0, 0)].abs();
                    if !mg_abs.is_finite() || mg_abs <= 1e-12 * full_abs.max(1e-300) {
                        let prev =
                            std::mem::replace(&mut iv_outcomes[0], Cr0Estimability::Estimable);
                        iv_outcomes[0] = prev.merge(Cr0Estimability::StructuralDependence(
                            "DmlPlr::estimate_all (IvType): leave-one-cluster-out Jacobian vanishes when one cluster is removed (single-cluster structural dependence)".to_owned(),
                        ));
                    }
                    continue;
                }

                let lu_ok = LuSolver::factor(j_mg.as_ref()).is_ok();
                match SvdSolver::factor_thin(j_mg.as_ref()) {
                    Ok(svd) => {
                        let s = svd.singular_values();
                        let s_max = s.first().copied().unwrap_or(0.0);
                        let s_min = s.last().copied().unwrap_or(0.0);
                        let tol_hi = (p_d as f64) * 1e-9 * s_max.max(1e-300);
                        if !lu_ok || !s_min.is_finite() || s_min <= tol_hi {
                            let rank_lo = svd.rank(Some((p_d as f64) * 1e-12))?;
                            let rank_hi = svd.rank(Some((p_d as f64) * 1e-9))?;
                            let v_mat = svd.v();
                            for (k, slot) in iv_outcomes.iter_mut().enumerate() {
                                let null_dist = |rk: usize| -> f64 {
                                    if rk >= v_mat.ncols() {
                                        return 0.0;
                                    }
                                    v_mat
                                        .submatrix(k, rk, 1, v_mat.ncols() - rk)
                                        .ok()
                                        .and_then(|sub| so_linalg::frobenius_norm(sub).ok())
                                        .unwrap_or(0.0)
                                };
                                let dist_lo = null_dist(rank_lo);
                                let dist_hi = null_dist(rank_hi);
                                let next = if dist_lo >= 1e-6 && dist_hi >= 1e-6 {
                                    Cr0Estimability::StructuralDependence(format!(
                                        "DmlPlr::estimate_all (IvType): treatment {k} is unidentifiable in leave-one-cluster-out Jacobian J_{{(-g)}} when one cluster is removed"
                                    ))
                                } else if dist_lo <= 1e-10 && dist_hi <= 1e-10 {
                                    Cr0Estimability::Estimable
                                } else {
                                    Cr0Estimability::NumericalUncertainty(format!(
                                        "DmlPlr::estimate_all (IvType): leave-one-cluster-out Jacobian identifiability is numerically ambiguous for treatment {k} (null distances {dist_lo:.3e}, {dist_hi:.3e})"
                                    ))
                                };
                                let prev = std::mem::replace(slot, Cr0Estimability::Estimable);
                                *slot = prev.merge(next);
                            }
                        }
                    }
                    Err(err) => {
                        for (k, slot) in iv_outcomes.iter_mut().enumerate() {
                            let prev = std::mem::replace(slot, Cr0Estimability::Estimable);
                            *slot = prev.merge(Cr0Estimability::NumericalUncertainty(format!(
                                "DmlPlr::estimate_all (IvType): leave-one-cluster-out SVD failed for treatment {k}: {err}"
                            )));
                        }
                    }
                }
            }
            iv_outcomes
        }
    };

    for (dst, jac) in outcomes.iter_mut().zip(jac_outcomes) {
        let prev = std::mem::replace(dst, Cr0Estimability::Estimable);
        *dst = prev.merge(jac);
    }
    Ok(outcomes)
}

/// Solve a linear Neyman-orthogonal PLR score directly to point estimates $\hat{\theta}$ and
/// exact `so-infer` signed unit contributions $c_i = -(n \hat{J})^{-1} \psi_i \in \mathbb{R}^{p_d}$.
fn solve_plr_contributions(
    y_rhs: &[f64],
    v_cols: &[Vec<f64>],
    a_cols: &[Vec<f64>],
    context: &str,
) -> SoResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = y_rhs.len();
    let nf = n as f64;
    let p_d = v_cols.len();

    if p_d == 1 {
        let v = &v_cols[0];
        let a = &a_cols[0];
        let psi_a: Vec<f64> = v.iter().zip(a.iter()).map(|(&vi, &ai)| -vi * ai).collect();
        let psi_b: Vec<f64> = v
            .iter()
            .zip(y_rhs.iter())
            .map(|(&vi, &yi)| vi * yi)
            .collect();
        let _j_mean = validate_dml_jacobian_1d(&psi_a, context)?;
        let n_j = neumaier_sum(&psi_a)?;
        let sum_b = neumaier_sum(&psi_b)?;
        let theta = -sum_b / n_j;
        if !theta.is_finite() {
            return Err(SoError::SingularMatrix(format!(
                "{context}: orthogonal score point estimate is non-finite"
            )));
        }
        let mut c = Vec::with_capacity(n);
        for (&ai, &bi) in psi_a.iter().zip(psi_b.iter()) {
            let ci = -(ai * theta + bi) / n_j;
            if !ci.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite signed influence contribution"
                )));
            }
            c.push(ci);
        }
        return Ok((vec![theta], vec![c]));
    }

    let (theta, j_inv) = solve_plr_jacobian(y_rhs, v_cols, a_cols, context)?;
    if theta.iter().any(|v| !v.is_finite()) {
        return Err(SoError::SingularMatrix(format!(
            "{context}: multi-treatment orthogonal score point estimate is non-finite"
        )));
    }

    let a_mat = Mat::from_fn(n, p_d, |i, l| a_cols[l][i]);
    let a_theta = so_linalg::mat_vec_mul(a_mat.as_ref(), &theta)?;
    let psi_raw = Mat::from_fn(n, p_d, |i, k| v_cols[k][i] * (y_rhs[i] - a_theta[i]));
    let contrib_mat = so_linalg::mat_mul_t(j_inv.as_ref(), psi_raw.as_ref())?;
    let mut c_cols = vec![vec![0.0_f64; n]; p_d];
    for (k, c_col) in c_cols.iter_mut().enumerate() {
        for (i, slot) in c_col.iter_mut().enumerate() {
            let c_ki = -contrib_mat[(k, i)] / nf;
            if !c_ki.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "{context}: non-finite signed influence contribution at row {i}, treatment {k}"
                )));
            }
            *slot = c_ki;
        }
    }

    Ok((theta, c_cols))
}

impl DmlPlr {
    /// Fit a Partially Linear Regression DoubleML model for treatment matrix `d` ($n \times p_d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, non-finite inputs, singular orthogonalized
    /// treatment covariance, or nuisance learner failure.
    pub fn fit(
        y: &[f64],
        d: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlPlr::fit", x, y)?;
        if d.nrows() != n || d.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DmlPlr::fit treatment matrix d".to_owned(),
                expected: n,
                actual: d.nrows(),
            });
        }
        validate_finite_mat("DmlPlr::fit d", d)?;
        config.validate("DmlPlr::fit", n)?;

        let p_d = d.ncols();
        let d_cols = extract_matrix_cols(d);

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                None,
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let mut targets: Vec<SharedRegressorTarget<'_>> = Vec::with_capacity(1 + p_d);
            targets.push((y, ml_l, rep_rng.split_stream(1).seed_value()));
            for (k, dk) in d_cols.iter().enumerate() {
                targets.push((
                    dk.as_slice(),
                    ml_m,
                    rep_rng.split_stream((k + 2) as u64).seed_value(),
                ));
            }
            let cross_preds = cross_fit_shared_regressors(x, &folds, &targets)?;
            let mut pred_iter = cross_preds.into_iter();
            let Some(l_hat) = pred_iter.next() else {
                return Err(SoError::InvalidInput(
                    "DmlPlr::fit internal cross-fit target mismatch".to_owned(),
                ));
            };
            let mut v_cols = Vec::with_capacity(p_d);
            for (dk, m_hat) in d_cols.iter().zip(pred_iter) {
                let vk: Vec<f64> = dk
                    .iter()
                    .zip(m_hat.iter())
                    .map(|(&di, &mi)| di - mi)
                    .collect();
                v_cols.push(vk);
            }

            let y_tilde: Vec<f64> = y
                .iter()
                .zip(l_hat.iter())
                .map(|(&yi, &li)| yi - li)
                .collect();

            let rep_out = match score {
                PlrScore::PartiallingOut => {
                    solve_plr_system(&y_tilde, &v_cols, &v_cols, config.clusters.as_deref())?
                }
                PlrScore::IvType => {
                    let pilot =
                        solve_plr_system(&y_tilde, &v_cols, &v_cols, config.clusters.as_deref())?;
                    let d_theta = so_linalg::mat_vec_mul(d, &pilot.coef)?;
                    let y_minus_dtheta: Vec<f64> = y
                        .iter()
                        .zip(d_theta.iter())
                        .map(|(&yi, &dt)| yi - dt)
                        .collect();
                    let g_hat = cross_fit_regressor(
                        x,
                        &y_minus_dtheta,
                        &folds,
                        ml_l,
                        rep_rng.split_stream((p_d + 10) as u64).seed_value(),
                    )?;
                    let y_minus_g: Vec<f64> = y
                        .iter()
                        .zip(g_hat.iter())
                        .map(|(&yi, &gi)| yi - gi)
                        .collect();
                    solve_plr_system(&y_minus_g, &v_cols, &d_cols, config.clusters.as_deref())?
                }
            };
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }

    /// Convenience wrapper for single-treatment [`DmlPlr::fit`] accepting `d: &[f64]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or estimation failure.
    pub fn fit_single(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        validate_vec_len("DmlPlr::fit_single d", d.len(), x.nrows())?;
        Self::fit(
            y,
            col_ref_from_slice(d).as_mat(),
            x,
            ml_l,
            ml_m,
            score,
            config,
        )
    }

    /// Fit a Partially Linear Regression DoubleML model aligned to `rows` and return one
    /// composable [`Estimate`] per treatment column ($p_d \ge 1$) sharing a single
    /// [`StageIdentity`] token with exact signed unit contributions $c_i = -(n \hat{J})^{-1}\psi_i$.
    ///
    /// When `rows` comes from a clustered [`so_infer::Sample`], cross-fitting folds are
    /// automatically grouped by `rows.cluster_codes()` and any `DmlConfig::clusters` that splits
    /// a root `Sample` cluster is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `config.n_rep != 1`,
    /// [`SoError::InsufficientObservations`] if `rows.len() < 4` or active clusters `< n_folds`,
    /// [`SoError::SingularMatrix`] if the empirical orthogonal score Jacobian $\hat{J}$ is singular,
    /// or [`SoError`] on invalid inputs or nuisance learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML PLR composable inference signature aligning rows, y, d, x, learners, score, and config"
    )]
    pub fn estimate_all(
        rows: &Rows,
        y: &[f64],
        d: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<Vec<Estimate>> {
        if config.n_rep == 0 {
            return Err(SoError::InvalidInput(
                "DmlPlr::estimate_all: DmlConfig::n_rep must be >= 1, got 0".to_owned(),
            ));
        }
        if config.n_rep != 1 {
            return Err(SoError::UnsupportedOperation(
                "composable linear Estimate requires DmlConfig::n_rep == 1; median-aggregated multi-split DML is non-linear across splits"
                    .to_owned(),
            ));
        }
        let n = rows.len();
        if n < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlPlr::estimate_all".to_owned(),
                required: 4,
                actual: n,
            });
        }
        let (nx, _) = validate_x_and_y("DmlPlr::estimate_all", x, y)?;
        validate_vec_len("DmlPlr::estimate_all rows vs x", nx, n)?;
        if d.nrows() != n || d.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DmlPlr::estimate_all treatment matrix d".to_owned(),
                expected: n,
                actual: d.nrows(),
            });
        }
        validate_finite_mat("DmlPlr::estimate_all d", d)?;
        config.validate("DmlPlr::estimate_all", n)?;

        let resolved_cl = resolve_dml_clusters_for_rows(rows, config, "DmlPlr::estimate_all")?;

        let p_d = d.ncols();
        let d_cols = extract_matrix_cols(d);

        let mut rep_streams = SoRng::seed(config.seed).split_streams(1);
        let mut rep_rng = rep_streams.remove(0);
        let folds = build_folds(
            n,
            config.n_folds,
            None,
            resolved_cl.eff_clusters.as_deref(),
            &mut rep_rng,
        )?;
        verify_folds_respect_sample_clusters(&folds, n, resolved_cl.sample_clusters.as_deref())?;

        let mut targets: Vec<SharedRegressorTarget<'_>> = Vec::with_capacity(1 + p_d);
        targets.push((y, ml_l, rep_rng.split_stream(1).seed_value()));
        for (k, dk) in d_cols.iter().enumerate() {
            targets.push((
                dk.as_slice(),
                ml_m,
                rep_rng.split_stream((k + 2) as u64).seed_value(),
            ));
        }
        let cross_preds = cross_fit_shared_regressors(x, &folds, &targets)?;
        let mut pred_iter = cross_preds.into_iter();
        let Some(l_hat) = pred_iter.next() else {
            return Err(SoError::InvalidInput(
                "DmlPlr::estimate_all internal cross-fit target mismatch".to_owned(),
            ));
        };
        validate_finite_slice("DmlPlr::estimate_all l_hat", &l_hat)?;

        let mut v_cols = Vec::with_capacity(p_d);
        for (dk, m_hat) in d_cols.iter().zip(pred_iter) {
            validate_finite_slice("DmlPlr::estimate_all m_hat", &m_hat)?;
            let vk: Vec<f64> = dk
                .iter()
                .zip(m_hat.iter())
                .map(|(&di, &mi)| di - mi)
                .collect();
            v_cols.push(vk);
        }

        let y_tilde: Vec<f64> = y
            .iter()
            .zip(l_hat.iter())
            .map(|(&yi, &li)| yi - li)
            .collect();

        let (theta, c_cols) = match score {
            PlrScore::PartiallingOut => {
                solve_plr_contributions(&y_tilde, &v_cols, &v_cols, "DmlPlr::estimate_all")?
            }
            PlrScore::IvType => {
                let (pilot_theta, _) =
                    solve_plr_contributions(&y_tilde, &v_cols, &v_cols, "DmlPlr::estimate_all")?;
                let d_theta = so_linalg::mat_vec_mul(d, &pilot_theta)?;
                let y_minus_dtheta: Vec<f64> = y
                    .iter()
                    .zip(d_theta.iter())
                    .map(|(&yi, &dt)| yi - dt)
                    .collect();
                let g_hat = cross_fit_regressor(
                    x,
                    &y_minus_dtheta,
                    &folds,
                    ml_l,
                    rep_rng.split_stream((p_d + 10) as u64).seed_value(),
                )?;
                validate_finite_slice("DmlPlr::estimate_all g_hat", &g_hat)?;
                let y_minus_g: Vec<f64> = y
                    .iter()
                    .zip(g_hat.iter())
                    .map(|(&yi, &gi)| yi - gi)
                    .collect();
                solve_plr_contributions(&y_minus_g, &v_cols, &d_cols, "DmlPlr::estimate_all")?
            }
        };

        let score_kind = match score {
            PlrScore::PartiallingOut => "partialling_out",
            PlrScore::IvType => "iv_type",
        };
        let mut checks = vec![VerifiedCheck {
            code: "dml_score_orthogonality_and_jacobian".to_owned(),
            outcome: CheckOutcome::Passed,
            detail: format!(
                "verified finite cross-fitted Neyman-orthogonal score (score={score_kind}, K={} folds, p_d={p_d}) and nonsingular empirical Jacobian J",
                config.n_folds
            ),
        }];
        if let Some(g_active) = resolved_cl.g_active {
            checks.push(VerifiedCheck {
                code: "dml_cluster_grouped_cross_fitting".to_owned(),
                outcome: CheckOutcome::Passed,
                detail: format!(
                    "verified all {g_active} active root Sample clusters are strictly nested within single cross-fitting folds (zero cluster-split leakage across train/eval folds)"
                ),
            });
        }
        let assumptions = dml_unverified_assumptions();

        let cr0_outcomes = check_dml_plr_loco_cr0(rows, d, &v_cols, &d_cols, score, &resolved_cl)?;

        let stage = StageIdentity::new();
        let mut out = Vec::with_capacity(p_d);
        for (k, ((&th_k, c_k), cr0_outcome)) in theta
            .iter()
            .zip(c_cols.iter())
            .zip(cr0_outcomes)
            .enumerate()
        {
            let mut est = Estimate::from_stage_contributions_two_part(
                rows,
                &stage,
                "dml_plr",
                th_k,
                0.0,
                0.0,
                c_k,
                format!("dml_plr[{k}]"),
            )?;
            match cr0_outcome {
                Cr0Estimability::Estimable => {}
                Cr0Estimability::StructuralDependence(reason) => {
                    est = est.with_cr0_restriction(reason, 1)?;
                }
                Cr0Estimability::NumericalUncertainty(reason) => {
                    est = est.with_cr0_numerical_uncertainty(reason)?;
                }
            }
            est = est.with_evidence_disclosures(checks.clone(), assumptions.clone())?;
            out.push(est);
        }
        Ok(out)
    }

    /// Fit a Partially Linear Regression DoubleML model aligned to `rows` and extract the
    /// composable [`Estimate`] for treatment column `target_col` (`0..d.ncols()`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `target_col >= d.ncols()`, or any error from
    /// [`DmlPlr::estimate_all`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML PLR composable inference signature aligning rows, y, d, x, target_col, learners, score, and config"
    )]
    pub fn estimate(
        rows: &Rows,
        y: &[f64],
        d: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        target_col: usize,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        score: PlrScore,
        config: &DmlConfig,
    ) -> SoResult<Estimate> {
        if target_col >= d.ncols() {
            return Err(SoError::InvalidInput(format!(
                "DmlPlr::estimate: target_col {target_col} out of bounds for treatment matrix with {} column(s)",
                d.ncols()
            )));
        }
        let mut all = Self::estimate_all(rows, y, d, x, ml_l, ml_m, score, config)?;
        Ok(all.swap_remove(target_col))
    }
}

// ============================================================================
// 2. DmlPliv (Partially Linear Instrumental Variable Model)
// ============================================================================

/// DoubleML Partially Linear Instrumental Variable (PLIV) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPliv;

impl DmlPliv {
    /// Fit a Partially Linear IV DoubleML model with endogenous treatment `d` and instrument `z`.
    ///
    /// Orthogonal score: $\psi(W; \theta, \eta) = (Z - m(X))\bigl[(Y - \ell(X)) - (D - r(X))\theta\bigr]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, weak/zero first stage, or nuisance learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML PLIV signature accepting y, d, z, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        z: &[f64],
        x: MatRef<'_, f64>,
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        ml_r: &dyn RegressorFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlPliv::fit", x, y)?;
        validate_vec_len("DmlPliv::fit d", d.len(), n)?;
        validate_vec_len("DmlPliv::fit z", z.len(), n)?;
        validate_finite_slice("DmlPliv::fit d", d)?;
        validate_finite_slice("DmlPliv::fit z", z)?;
        config.validate("DmlPliv::fit", n)?;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                None,
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let targets: [SharedRegressorTarget<'_>; 3] = [
                (y, ml_l, rep_rng.split_stream(1).seed_value()),
                (z, ml_m, rep_rng.split_stream(2).seed_value()),
                (d, ml_r, rep_rng.split_stream(3).seed_value()),
            ];
            let cross_preds = cross_fit_shared_regressors(x, &folds, &targets)?;
            let mut pred_iter = cross_preds.into_iter();
            let (Some(l_hat), Some(m_hat), Some(r_hat)) =
                (pred_iter.next(), pred_iter.next(), pred_iter.next())
            else {
                return Err(SoError::InvalidInput(
                    "DmlPliv::fit internal cross-fit target mismatch".to_owned(),
                ));
            };

            let mut psi_a = Vec::with_capacity(n);
            let mut psi_b = Vec::with_capacity(n);
            for i in 0..n {
                let u_i = y[i] - l_hat[i];
                let v_i = z[i] - m_hat[i];
                let w_i = d[i] - r_hat[i];
                psi_a.push(-v_i * w_i);
                psi_b.push(v_i * u_i);
            }
            reps.push(solve_scalar_score(
                "DmlPliv",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 3. DmlIrm (Interactive Regression Model — Binary Treatment ATE & ATTE)
// ============================================================================

/// Target estimand score for [`DmlIrm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IrmScore {
    /// Average Treatment Effect (ATE).
    #[default]
    Ate,
    /// Average Treatment Effect on the Treated (ATTE).
    Atte,
}

/// DoubleML Interactive Regression Model (IRM) for binary treatments (ATE & ATTE).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlIrm;

impl DmlIrm {
    /// Fit a DoubleML Interactive Regression Model for binary treatment `d` ($0/1$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, insufficient treated/control
    /// observations, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        score: IrmScore,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlIrm::fit", x, y)?;
        validate_vec_len("DmlIrm::fit d", d.len(), n)?;
        validate_binary_slice("DmlIrm::fit d", d)?;
        config.validate("DmlIrm::fit", n)?;

        let n_treated = d.iter().filter(|&&v| v >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIrm::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mask0: Vec<bool> = d.iter().map(|&v| v < 0.5).collect();
        let mask1: Vec<bool> = d.iter().map(|&v| v >= 0.5).collect();
        let p_hat = (n_treated as f64) / (n as f64);

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask0),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;

            let (psi_a, psi_b, sens) = match score {
                IrmScore::Ate => {
                    let g1_hat = cross_fit_subset_regressor(
                        x,
                        y,
                        Some(&mask1),
                        &folds,
                        ml_g,
                        rep_rng.split_stream(3).seed_value(),
                    )?;
                    let psi_a = vec![-1.0_f64; n];
                    let psi_b: Vec<f64> = (0..n)
                        .map(|i| {
                            let di = d[i];
                            let mi = m_hat[i];
                            g1_hat[i] - g0_hat[i] + di * (y[i] - g1_hat[i]) / mi
                                - (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi)
                        })
                        .collect();
                    let u_resid: Vec<f64> = (0..n)
                        .map(|i| y[i] - d[i] * g1_hat[i] - (1.0 - d[i]) * g0_hat[i])
                        .collect();
                    let m_alpha: Vec<f64> = m_hat
                        .iter()
                        .map(|&mi| 1.0 / mi + 1.0 / (1.0 - mi))
                        .collect();
                    let riesz_rep: Vec<f64> = (0..n)
                        .map(|i| d[i] / m_hat[i] - (1.0 - d[i]) / (1.0 - m_hat[i]))
                        .collect();
                    let sens = Some(vec![sensitivity_from_residuals_and_riesz(
                        &u_resid, &m_alpha, riesz_rep,
                    )]);
                    (psi_a, psi_b, sens)
                }
                IrmScore::Atte => {
                    let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
                    let psi_b: Vec<f64> = (0..n)
                        .map(|i| {
                            let di = d[i];
                            let mi = m_hat[i];
                            (di * (y[i] - g0_hat[i])
                                - mi * (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi))
                                / p_hat
                        })
                        .collect();
                    let sens = cross_fit_subset_regressor(
                        x,
                        y,
                        Some(&mask1),
                        &folds,
                        ml_g,
                        rep_rng.split_stream(3).seed_value(),
                    )
                    .ok()
                    .map(|g1_hat| {
                        let u_resid: Vec<f64> = (0..n)
                            .map(|i| y[i] - d[i] * g1_hat[i] - (1.0 - d[i]) * g0_hat[i])
                            .collect();
                        let m_alpha: Vec<f64> = (0..n)
                            .map(|i| {
                                let w_i = d[i] / p_hat;
                                let w_bar_i = m_hat[i] / p_hat;
                                w_i * w_bar_i * (1.0 / m_hat[i] + 1.0 / (1.0 - m_hat[i]))
                            })
                            .collect();
                        let riesz_rep: Vec<f64> = (0..n)
                            .map(|i| {
                                let w_bar_i = m_hat[i] / p_hat;
                                w_bar_i * (d[i] / m_hat[i] - (1.0 - d[i]) / (1.0 - m_hat[i]))
                            })
                            .collect();
                        vec![sensitivity_from_residuals_and_riesz(
                            &u_resid, &m_alpha, riesz_rep,
                        )]
                    });
                    (psi_a, psi_b, sens)
                }
            };

            let mut rep_out =
                solve_scalar_score("DmlIrm", psi_a, psi_b, config.clusters.as_deref())?;
            rep_out.sensitivity_elements = sens;
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }

    /// Fit a DoubleML Interactive Regression Model (binary treatment `d` in `{0, 1}`,
    /// [`IrmScore::Ate`] or [`IrmScore::Atte`]) aligned to `rows` and return a composable
    /// [`Estimate`] with exact signed unit contributions $c_i = \psi_i / n$.
    ///
    /// Enforces strict positivity / overlap on unclipped out-of-fold propensity predictions
    /// (zero silent clamping or constant-arm fallback), exact `p = E[D]` orthogonality
    /// in ATTE (`-(D_i / p_hat) * theta_hat`), and cluster-aware cross-fitting
    /// whenever `rows` belongs to a clustered [`so_infer::Sample`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `config.n_rep != 1`,
    /// [`SoError::NumericalInstability`] on unclipped out-of-fold propensity overlap violation,
    /// [`SoError::InsufficientObservations`] if sample/arm/cluster counts are insufficient,
    /// or [`SoError`] on invalid inputs or learner failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML IRM composable inference signature aligning rows, y, d, x, learners, score, and config"
    )]
    pub fn estimate(
        rows: &Rows,
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        score: IrmScore,
        config: &DmlConfig,
    ) -> SoResult<Estimate> {
        if config.n_rep == 0 {
            return Err(SoError::InvalidInput(
                "DmlIrm::estimate: DmlConfig::n_rep must be >= 1, got 0".to_owned(),
            ));
        }
        if config.n_rep != 1 {
            return Err(SoError::UnsupportedOperation(
                "composable linear Estimate requires DmlConfig::n_rep == 1; median-aggregated multi-split DML is non-linear across splits"
                    .to_owned(),
            ));
        }
        let n = rows.len();
        if n < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIrm::estimate".to_owned(),
                required: 4,
                actual: n,
            });
        }
        let (nx, _) = validate_x_and_y("DmlIrm::estimate", x, y)?;
        validate_vec_len("DmlIrm::estimate rows vs x", nx, n)?;
        validate_vec_len("DmlIrm::estimate d", d.len(), n)?;
        validate_binary_slice("DmlIrm::estimate d", d)?;
        config.validate("DmlIrm::estimate", n)?;

        let n_treated = d.iter().filter(|&&v| v >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIrm::estimate treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let resolved_cl = resolve_dml_clusters_for_rows(rows, config, "DmlIrm::estimate")?;

        let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mask0: Vec<bool> = d.iter().map(|&v| v < 0.5).collect();
        let mask1: Vec<bool> = d.iter().map(|&v| v >= 0.5).collect();
        let nf = n as f64;
        let p_hat = (n_treated as f64) / nf;

        let mut rep_streams = SoRng::seed(config.seed).split_streams(1);
        let mut rep_rng = rep_streams.remove(0);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&strata),
            resolved_cl.eff_clusters.as_deref(),
            &mut rep_rng,
        )?;
        verify_folds_respect_sample_clusters(&folds, n, resolved_cl.sample_clusters.as_deref())?;

        let m_raw =
            cross_fit_classifier_strict(x, d, &folds, ml_m, rep_rng.split_stream(1).seed_value())?;
        validate_finite_slice("DmlIrm::estimate m_hat", &m_raw)?;

        let mut m_min = f64::INFINITY;
        let mut m_max = f64::NEG_INFINITY;
        for (i, &mi) in m_raw.iter().enumerate() {
            if !(0.0..=1.0).contains(&mi) {
                return Err(SoError::InvalidInput(format!(
                    "DmlIrm::estimate: out-of-fold propensity m_hat[{i}] = {mi} lies outside [0, 1]"
                )));
            }
            m_min = m_min.min(mi);
            m_max = m_max.max(mi);
        }

        let tau = config.propensity_clip;
        let hi_bound = 1.0 - tau;
        match score {
            IrmScore::Ate => {
                let n_viol = m_raw
                    .iter()
                    .filter(|&&mi| mi < tau || mi > hi_bound)
                    .count();
                if n_viol > 0 {
                    return Err(SoError::NumericalInstability(format!(
                        "DmlIrm(Ate) overlap violation: {n_viol}/{n} out-of-fold propensity score(s) fell outside [{tau}, {hi_bound}] (min={m_min:.6e}, max={m_max:.6e})"
                    )));
                }
            }
            IrmScore::Atte => {
                if p_hat < tau {
                    return Err(SoError::NumericalInstability(format!(
                        "DmlIrm(Atte) overlap violation: marginal treated share p_hat={p_hat:.6e} fell below tau={tau:.6e}"
                    )));
                }
                let n_viol = m_raw.iter().filter(|&&mi| mi > hi_bound).count();
                if n_viol > 0 {
                    return Err(SoError::NumericalInstability(format!(
                        "DmlIrm(Atte) overlap violation: {n_viol}/{n} out-of-fold propensity score(s) exceeded 1 - tau = {hi_bound} (min={m_min:.6e}, max={m_max:.6e})"
                    )));
                }
            }
        }

        let g0_hat = cross_fit_subset_regressor(
            x,
            y,
            Some(&mask0),
            &folds,
            ml_g,
            rep_rng.split_stream(2).seed_value(),
        )?;
        validate_finite_slice("DmlIrm::estimate g0_hat", &g0_hat)?;

        let (theta, signed, score_kind) = match score {
            IrmScore::Ate => {
                let g1_hat = cross_fit_subset_regressor(
                    x,
                    y,
                    Some(&mask1),
                    &folds,
                    ml_g,
                    rep_rng.split_stream(3).seed_value(),
                )?;
                validate_finite_slice("DmlIrm::estimate g1_hat", &g1_hat)?;
                let psi_b: Vec<f64> = (0..n)
                    .map(|i| {
                        let di = d[i];
                        let mi = m_raw[i];
                        g1_hat[i] - g0_hat[i] + di * (y[i] - g1_hat[i]) / mi
                            - (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi)
                    })
                    .collect();
                validate_finite_slice("DmlIrm::estimate psi_b", &psi_b)?;
                let th = neumaier_sum(&psi_b)? / nf;
                if !th.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "DmlIrm(Ate): point estimate is non-finite".to_owned(),
                    ));
                }
                let c: Vec<f64> = psi_b.iter().map(|&bi| (bi - th) / nf).collect();
                (th, c, "ate")
            }
            IrmScore::Atte => {
                let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
                let psi_b: Vec<f64> = (0..n)
                    .map(|i| {
                        let di = d[i];
                        let mi = m_raw[i];
                        (di * (y[i] - g0_hat[i])
                            - mi * (1.0 - di) * (y[i] - g0_hat[i]) / (1.0 - mi))
                            / p_hat
                    })
                    .collect();
                validate_finite_slice("DmlIrm::estimate psi_b", &psi_b)?;
                let _j_mean = validate_dml_jacobian_1d(&psi_a, "DmlIrm::estimate")?;
                let n_j = neumaier_sum(&psi_a)?;
                let sum_b = neumaier_sum(&psi_b)?;
                let th = -sum_b / n_j;
                if !th.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "DmlIrm(Atte): point estimate is non-finite".to_owned(),
                    ));
                }
                let c: Vec<f64> = psi_a
                    .iter()
                    .zip(psi_b.iter())
                    .map(|(&ai, &bi)| -(ai * th + bi) / n_j)
                    .collect();
                (th, c, "atte")
            }
        };

        let mut checks = vec![
            VerifiedCheck {
                code: "dml_score_orthogonality_and_jacobian".to_owned(),
                outcome: CheckOutcome::Passed,
                detail: format!(
                    "verified finite cross-fitted Neyman-orthogonal score (score={score_kind}, K={} folds, p_d=1) and nonsingular empirical Jacobian J",
                    config.n_folds
                ),
            },
            VerifiedCheck {
                code: "dml_propensity_overlap".to_owned(),
                outcome: CheckOutcome::Passed,
                detail: format!(
                    "verified unclipped out-of-fold propensity scores strictly satisfy positivity margin tau={tau:.4} (range=[{m_min:.4}, {m_max:.4}])"
                ),
            },
        ];
        if let Some(g_active) = resolved_cl.g_active {
            checks.push(VerifiedCheck {
                code: "dml_cluster_grouped_cross_fitting".to_owned(),
                outcome: CheckOutcome::Passed,
                detail: format!(
                    "verified all {g_active} active root Sample clusters are strictly nested within single cross-fitting folds (zero cluster-split leakage across train/eval folds)"
                ),
            });
        }
        let assumptions = dml_unverified_assumptions();

        let stage = StageIdentity::new();
        Estimate::from_stage_contributions_two_part(
            rows,
            &stage,
            "dml_irm",
            theta,
            0.0,
            0.0,
            &signed,
            format!("dml_irm[{score_kind}]"),
        )?
        .with_evidence_disclosures(checks, assumptions)
    }
}

// ============================================================================
// 4. DmlIivm (Interactive Instrumental Variable Model — Binary Z & D LATE)
// ============================================================================

/// DoubleML Interactive Instrumental Variable Model (IIVM) for Local Average Treatment
/// Effects (LATE) with binary instrument $Z$ and binary treatment $D$.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlIivm;

impl DmlIivm {
    /// Fit a DoubleML Interactive IV Model estimating LATE under binary $Z$ and binary $D$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`z`, weak compliance first stage,
    /// or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML IIVM signature accepting y, d, z, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        z: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        ml_r: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlIivm::fit", x, y)?;
        validate_vec_len("DmlIivm::fit d", d.len(), n)?;
        validate_vec_len("DmlIivm::fit z", z.len(), n)?;
        validate_binary_slice("DmlIivm::fit d", d)?;
        validate_binary_slice("DmlIivm::fit z", z)?;
        config.validate("DmlIivm::fit", n)?;

        let n_z1 = z.iter().filter(|&&v| v >= 0.5).count();
        if n_z1 < 4 || n - n_z1 < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlIivm::fit instrument arms".to_owned(),
                required: 4,
                actual: n_z1.min(n - n_z1),
            });
        }

        let strata: Vec<i32> = z
            .iter()
            .zip(d.iter())
            .map(|(&zi, &di)| 2 * i32::from(zi >= 0.5) + i32::from(di >= 0.5))
            .collect();
        let z0_mask: Vec<bool> = z.iter().map(|&zi| zi < 0.5).collect();
        let z1_mask: Vec<bool> = z.iter().map(|&zi| zi >= 0.5).collect();

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                z,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&z0_mask),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let g1_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&z1_mask),
                &folds,
                ml_g,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let r0_hat = cross_fit_subset_classifier(
                x,
                d,
                Some(&z0_mask),
                &folds,
                ml_r,
                config.propensity_clip,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let r1_hat = cross_fit_subset_classifier(
                x,
                d,
                Some(&z1_mask),
                &folds,
                ml_r,
                config.propensity_clip,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let mut psi_a = Vec::with_capacity(n);
            let mut psi_b = Vec::with_capacity(n);
            for i in 0..n {
                let zi = z[i];
                let mi = m_hat[i];
                let comp_i = r1_hat[i] - r0_hat[i] + zi * (d[i] - r1_hat[i]) / mi
                    - (1.0 - zi) * (d[i] - r0_hat[i]) / (1.0 - mi);
                let itt_i = g1_hat[i] - g0_hat[i] + zi * (y[i] - g1_hat[i]) / mi
                    - (1.0 - zi) * (y[i] - g0_hat[i]) / (1.0 - mi);
                psi_a.push(-comp_i);
                psi_b.push(itt_i);
            }

            reps.push(solve_scalar_score(
                "DmlIivm",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 5. DmlDid (Panel) & DmlDidCs (Repeated Cross-Section) DoubleML DiD
// ============================================================================

/// Panel DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020; Chang 2020)
/// estimating the Average Treatment Effect on the Treated (ATT) under conditional
/// parallel trends.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlDid;

impl DmlDid {
    /// Fit Panel DoubleML DiD given pre-period outcome `y0`, post-period outcome `y1`,
    /// binary treatment-group indicator `d`, and covariates `x`.
    ///
    /// When `in_sample_normalization` is `true`, uses exact Hajek-normalized inverse-propensity
    /// weights (Sant'Anna–Zhao DRDID / `DoubleMLDID` default).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`, or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML Panel DiD signature accepting y0, y1, d, x, learners, normalization, and config"
    )]
    pub fn fit(
        y0: &[f64],
        y1: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        in_sample_normalization: bool,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlDid::fit", x, y0)?;
        validate_vec_len("DmlDid::fit y1", y1.len(), n)?;
        validate_finite_slice("DmlDid::fit y1", y1)?;
        validate_vec_len("DmlDid::fit d", d.len(), n)?;
        validate_binary_slice("DmlDid::fit d", d)?;
        config.validate("DmlDid::fit", n)?;

        let n_treated = d.iter().filter(|&&v| v >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlDid::fit treatment groups".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let dy: Vec<f64> = y1.iter().zip(y0.iter()).map(|(&a, &b)| a - b).collect();
        let strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mask0: Vec<bool> = d.iter().map(|&v| v < 0.5).collect();
        let mask1: Vec<bool> = d.iter().map(|&v| v >= 0.5).collect();
        let nf = n as f64;
        let p_hat = (n_treated as f64) / nf;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                &dy,
                Some(&mask0),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;

            let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
            let (psi_b, m_alpha, riesz_rep): (Vec<f64>, Vec<f64>, Vec<f64>) =
                if in_sample_normalization {
                    let w0: Vec<f64> = (0..n)
                        .map(|i| m_hat[i] * (1.0 - d[i]) / (1.0 - m_hat[i]))
                        .collect();
                    let bar_w0 = (w0.iter().sum::<f64>() / nf).max(1e-12);
                    let pb = (0..n)
                        .map(|i| (d[i] / p_hat - w0[i] / bar_w0) * (dy[i] - g0_hat[i]))
                        .collect();
                    let ma = (0..n)
                        .map(|i| {
                            let odds = m_hat[i] / (1.0 - m_hat[i]);
                            (d[i] / p_hat) * (1.0 / p_hat + odds / bar_w0)
                        })
                        .collect();
                    let rr = (0..n).map(|i| d[i] / p_hat - w0[i] / bar_w0).collect();
                    (pb, ma, rr)
                } else {
                    let pb = (0..n)
                        .map(|i| {
                            ((d[i] - m_hat[i]) / (p_hat * (1.0 - m_hat[i]))) * (dy[i] - g0_hat[i])
                        })
                        .collect();
                    let ma = (0..n)
                        .map(|i| {
                            let odds = m_hat[i] / (1.0 - m_hat[i]);
                            (d[i] / (p_hat * p_hat)) * (1.0 + odds)
                        })
                        .collect();
                    let rr = (0..n)
                        .map(|i| {
                            let odds = m_hat[i] / (1.0 - m_hat[i]);
                            d[i] / p_hat - ((1.0 - d[i]) / p_hat) * odds
                        })
                        .collect();
                    (pb, ma, rr)
                };

            let mut rep_out =
                solve_scalar_score("DmlDid", psi_a, psi_b, config.clusters.as_deref())?;
            if let Ok(g1_hat) = cross_fit_subset_regressor(
                x,
                &dy,
                Some(&mask1),
                &folds,
                ml_g,
                rep_rng.split_stream(3).seed_value(),
            ) {
                let u_resid: Vec<f64> = (0..n)
                    .map(|i| dy[i] - d[i] * g1_hat[i] - (1.0 - d[i]) * g0_hat[i])
                    .collect();
                rep_out.sensitivity_elements = Some(vec![sensitivity_from_residuals_and_riesz(
                    &u_resid, &m_alpha, riesz_rep,
                )]);
            }
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

/// Repeated Cross-Section DoubleML Difference-in-Differences (Sant'Anna & Zhao 2020,
/// Theorem 3.4) estimating the locally efficient Doubly Robust ATT.
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlDidCs;

impl DmlDidCs {
    /// Fit Repeated Cross-Section DoubleML DiD given outcome `y`, binary treatment-group
    /// indicator `d`, binary post-period indicator `t_post`, and covariates `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`t_post`, empty `(d, t)` cells,
    /// or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        t_post: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlDidCs::fit", x, y)?;
        validate_vec_len("DmlDidCs::fit d", d.len(), n)?;
        validate_vec_len("DmlDidCs::fit t_post", t_post.len(), n)?;
        validate_binary_slice("DmlDidCs::fit d", d)?;
        validate_binary_slice("DmlDidCs::fit t_post", t_post)?;
        config.validate("DmlDidCs::fit", n)?;

        let mask00: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && t_post[i] < 0.5).collect();
        let mask01: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && t_post[i] >= 0.5).collect();
        let mask10: Vec<bool> = (0..n).map(|i| d[i] >= 0.5 && t_post[i] < 0.5).collect();
        let mask11: Vec<bool> = (0..n).map(|i| d[i] >= 0.5 && t_post[i] >= 0.5).collect();
        let min_cell = [&mask00, &mask01, &mask10, &mask11]
            .iter()
            .map(|m| m.iter().filter(|&&b| b).count())
            .min()
            .unwrap_or(0);
        if min_cell < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlDidCs::fit (d, t_post) cells".to_owned(),
                required: 4,
                actual: min_cell,
            });
        }

        let strata: Vec<i32> = d
            .iter()
            .zip(t_post.iter())
            .map(|(&di, &ti)| 2 * i32::from(di >= 0.5) + i32::from(ti >= 0.5))
            .collect();
        let nf = n as f64;
        let p_hat = (d.iter().filter(|&&v| v >= 0.5).count() as f64) / nf;

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let g00 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask00),
                &folds,
                ml_g,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let g01 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask01),
                &folds,
                ml_g,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let g10 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask10),
                &folds,
                ml_g,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let g11 = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask11),
                &folds,
                ml_g,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let mut w11 = Vec::with_capacity(n);
            let mut w10 = Vec::with_capacity(n);
            let mut w01 = Vec::with_capacity(n);
            let mut w00 = Vec::with_capacity(n);
            for i in 0..n {
                let di = d[i];
                let ti = t_post[i];
                let odds = m_hat[i] / (1.0 - m_hat[i]);
                w11.push(di * ti);
                w10.push(di * (1.0 - ti));
                w01.push(odds * (1.0 - di) * ti);
                w00.push(odds * (1.0 - di) * (1.0 - ti));
            }
            let bar_w11 = (w11.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w10 = (w10.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w01 = (w01.iter().sum::<f64>() / nf).max(1e-12);
            let bar_w00 = (w00.iter().sum::<f64>() / nf).max(1e-12);

            let psi_a: Vec<f64> = d.iter().map(|&di| -di / p_hat).collect();
            let psi_b: Vec<f64> = (0..n)
                .map(|i| {
                    (w11[i] / bar_w11) * (y[i] - g11[i])
                        - (w10[i] / bar_w10) * (y[i] - g10[i])
                        - (w01[i] / bar_w01) * (y[i] - g01[i])
                        + (w00[i] / bar_w00) * (y[i] - g00[i])
                        + (d[i] / p_hat) * ((g11[i] - g10[i]) - (g01[i] - g00[i]))
                })
                .collect();

            reps.push(solve_scalar_score(
                "DmlDidCs",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 6. DmlSsm (DoubleML Sample Selection Model under MAR)
// ============================================================================

/// DoubleML Sample Selection Model under Missing-At-Random (MAR) outcome selection
/// (Bia, Huber & Lafférs 2023, *JBES*): identifies the population ATE when outcome $Y$
/// is observed only for selected units ($S_i = 1$).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlSsm;

impl DmlSsm {
    /// Fit DoubleML Sample Selection under MAR given outcome `y` (entries with `s_selected == 0`
    /// are ignored during outcome regression and score evaluation), binary treatment `d`,
    /// binary outcome-selection indicator `s_selected`, and covariates `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary `d`/`s_selected`, insufficient
    /// observed observations per arm, or nuisance fitting failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML SSM signature accepting y, d, s_selected, x and 3 pluggable nuisance learners"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        s_selected: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_pi: &dyn ClassifierFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlSsm::fit", x, y)?;
        validate_vec_len("DmlSsm::fit d", d.len(), n)?;
        validate_vec_len("DmlSsm::fit s_selected", s_selected.len(), n)?;
        validate_binary_slice("DmlSsm::fit d", d)?;
        validate_binary_slice("DmlSsm::fit s_selected", s_selected)?;
        config.validate("DmlSsm::fit", n)?;

        let mask_d0: Vec<bool> = d.iter().map(|&di| di < 0.5).collect();
        let mask_d1: Vec<bool> = d.iter().map(|&di| di >= 0.5).collect();
        let mask_d0_s1: Vec<bool> = (0..n).map(|i| d[i] < 0.5 && s_selected[i] >= 0.5).collect();
        let mask_d1_s1: Vec<bool> = (0..n)
            .map(|i| d[i] >= 0.5 && s_selected[i] >= 0.5)
            .collect();

        let n_d0_s1 = mask_d0_s1.iter().filter(|&&b| b).count();
        let n_d1_s1 = mask_d1_s1.iter().filter(|&&b| b).count();
        if n_d0_s1 < 4 || n_d1_s1 < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlSsm::fit selected treated/control outcomes".to_owned(),
                required: 4,
                actual: n_d0_s1.min(n_d1_s1),
            });
        }

        let strata: Vec<i32> = d
            .iter()
            .zip(s_selected.iter())
            .map(|(&di, &si)| 2 * i32::from(di >= 0.5) + i32::from(si >= 0.5))
            .collect();

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;

            let m_hat = cross_fit_classifier(
                x,
                d,
                &folds,
                ml_m,
                config.propensity_clip,
                rep_rng.split_stream(1).seed_value(),
            )?;
            let pi0_hat = cross_fit_subset_classifier(
                x,
                s_selected,
                Some(&mask_d0),
                &folds,
                ml_pi,
                config.propensity_clip,
                rep_rng.split_stream(2).seed_value(),
            )?;
            let pi1_hat = cross_fit_subset_classifier(
                x,
                s_selected,
                Some(&mask_d1),
                &folds,
                ml_pi,
                config.propensity_clip,
                rep_rng.split_stream(3).seed_value(),
            )?;
            let g0_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask_d0_s1),
                &folds,
                ml_g,
                rep_rng.split_stream(4).seed_value(),
            )?;
            let g1_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&mask_d1_s1),
                &folds,
                ml_g,
                rep_rng.split_stream(5).seed_value(),
            )?;

            let psi_a = vec![-1.0_f64; n];
            let psi_b: Vec<f64> = (0..n)
                .map(|i| {
                    let di = d[i];
                    let si = s_selected[i];
                    let mi = m_hat[i];
                    g1_hat[i] - g0_hat[i] + di * si * (y[i] - g1_hat[i]) / (mi * pi1_hat[i])
                        - (1.0 - di) * si * (y[i] - g0_hat[i]) / ((1.0 - mi) * pi0_hat[i])
                })
                .collect();

            reps.push(solve_scalar_score(
                "DmlSsm",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?);
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

// ============================================================================
// 7. Simultaneous Multiplier Bootstrap & Romano–Wolf Stepdown Inference
// ============================================================================

/// Multiplier distribution used in [`multiplier_bootstrap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiplierBootMethod {
    /// Standard Gaussian multipliers $\xi_i \sim \mathcal{N}(0, 1)$.
    #[default]
    Normal,
    /// Rademacher multipliers $\xi_i \in \{-1, +1\}$ with probability $1/2$.
    Rademacher,
    /// Mammen (1993) two-point wild multipliers ($\mathbb{E}[\xi] = 0, \mathbb{E}[\xi^2] = \mathbb{E}[\xi^3] = 1$).
    Wild,
}

/// Simultaneous inference result returned by [`multiplier_bootstrap`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiplierBootstrapResult {
    /// Simultaneous $(1 - \alpha)$ critical value $c_{1 - \alpha}$ from $\max_k |t_k^*|$.
    pub critical_value: f64,
    /// Marginal score-based standard errors per target coordinate $k \in 0..K$.
    pub std_errors: Vec<f64>,
    /// Observed marginal test statistics $t_k = \hat{\theta}_k / \widehat{\mathrm{SE}}_k$.
    pub t_stats: Vec<f64>,
    /// Simultaneous uniform $(1 - \alpha)$ confidence bands $[\hat{\theta}_k \pm c_{1 - \alpha}\widehat{\mathrm{SE}}_k]$.
    pub joint_conf_int: Vec<ConfInt>,
    /// Romano–Wolf (2005) stepdown FWER-adjusted two-sided $p$-values.
    pub romano_wolf_p_values: Vec<f64>,
    /// Marginal unadjusted asymptotic two-sided $p$-values.
    pub unadjusted_p_values: Vec<f64>,
    /// Number of bootstrap replications executed.
    pub n_boot: usize,
    /// Family-wise significance level $\alpha$.
    pub alpha: f64,
}

/// Simultaneous Gaussian / Rademacher / Mammen Wild multiplier bootstrap across $K$
/// DoubleML estimates, computing the exact simultaneous critical value $c_{1-\alpha}$,
/// joint uniform confidence bands, and Romano–Wolf (2005) stepdown adjusted $p$-values.
///
/// # Errors
///
/// Returns [`SoError`] on mismatched dimensions, empty inputs, `n_boot == 0`, invalid `alpha`,
/// or singular orthogonal score Jacobians.
pub fn multiplier_bootstrap(
    estimates: &[f64],
    psi_list: &[Vec<f64>],
    psi_a_list: &[Vec<f64>],
    n_boot: usize,
    method: MultiplierBootMethod,
    alpha: f64,
    seed: u64,
) -> SoResult<MultiplierBootstrapResult> {
    let k_dim = estimates.len();
    if k_dim == 0 {
        return Err(SoError::InvalidInput(
            "multiplier_bootstrap requires at least 1 estimate".to_owned(),
        ));
    }
    validate_vec_len("multiplier_bootstrap psi_list", psi_list.len(), k_dim)?;
    validate_vec_len("multiplier_bootstrap psi_a_list", psi_a_list.len(), k_dim)?;
    validate_finite_slice("multiplier_bootstrap estimates", estimates)?;
    if n_boot == 0 {
        return Err(SoError::InvalidInput(
            "multiplier_bootstrap requires n_boot >= 1".to_owned(),
        ));
    }
    validate_alpha("multiplier_bootstrap", alpha)?;

    let n = psi_list[0].len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "multiplier_bootstrap".to_owned(),
            required: 2,
            actual: n,
        });
    }

    let nf = n as f64;
    let mut std_errors = Vec::with_capacity(k_dim);
    let mut t_stats = Vec::with_capacity(k_dim);
    let mut unadjusted_p_values = Vec::with_capacity(k_dim);
    let mut norm_scores = Mat::<f64>::zeros(k_dim, n);

    for k in 0..k_dim {
        validate_vec_len("multiplier_bootstrap psi_k", psi_list[k].len(), n)?;
        validate_vec_len("multiplier_bootstrap psi_a_k", psi_a_list[k].len(), n)?;
        validate_finite_slice("multiplier_bootstrap psi_k", &psi_list[k])?;
        validate_finite_slice("multiplier_bootstrap psi_a_k", &psi_a_list[k])?;

        let j_k = validate_dml_jacobian_1d(
            &psi_a_list[k],
            &format!("multiplier_bootstrap coordinate {k}"),
        )?;
        let se_k = so_linalg::l2_norm(&psi_list[k]) / nf / j_k.abs();
        let t_k = if se_k > 0.0 { estimates[k] / se_k } else { 0.0 };
        std_errors.push(se_k);
        t_stats.push(t_k);
        unadjusted_p_values.push(normal_two_sided_p(t_k));

        let denom = nf * j_k * se_k;
        if denom.abs() > 0.0 && (1.0 / denom).is_finite() {
            for (i, &v) in psi_list[k].iter().enumerate() {
                norm_scores[(k, i)] = v / denom;
            }
        }
    }

    let sqrt5 = 5.0_f64.sqrt();
    let wild_lo = -0.5 * (sqrt5 - 1.0);
    let wild_hi = 0.5 * (sqrt5 + 1.0);
    let wild_p_lo = (sqrt5 + 1.0) / (2.0 * sqrt5);

    let streams = SoRng::seed(seed).split_streams(n_boot);
    let boot_abs_t: Vec<Vec<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut xi = Vec::with_capacity(n);
            for _ in 0..n {
                let w = match method {
                    MultiplierBootMethod::Normal => rng.standard_normal(),
                    MultiplierBootMethod::Rademacher => {
                        if rng.next_u64() & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    MultiplierBootMethod::Wild => {
                        if rng.next_f64() < wild_p_lo {
                            wild_lo
                        } else {
                            wild_hi
                        }
                    }
                };
                xi.push(w);
            }
            let mut row = vec![0.0_f64; k_dim];
            so_linalg::mat_vec_mul_into(norm_scores.as_ref(), &xi, &mut row)?;
            for v in &mut row {
                *v = v.abs();
            }
            Ok(row)
        })
        .collect::<SoResult<_>>()?;

    // Simultaneous critical value c_{1 - alpha} = quantile_{1 - alpha}(max_k |t_{b, k}^*|).
    let mut max_stats: Vec<f64> = boot_abs_t
        .iter()
        .map(|row| so_linalg::inf_norm(row))
        .collect();
    max_stats.sort_by(f64::total_cmp);
    let q_idx = (((1.0 - alpha) * (n_boot as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(n_boot - 1);
    let critical_value = max_stats[q_idx];

    let mut joint_conf_int = Vec::with_capacity(k_dim);
    for (&est, &se) in estimates.iter().zip(std_errors.iter()) {
        let half = critical_value * se;
        joint_conf_int.push(ConfInt::new(est - half, est + half, 1.0 - alpha)?);
    }

    // Romano-Wolf (2005) stepdown FWER-adjusted p-values.
    let mut order: Vec<usize> = (0..k_dim).collect();
    order.sort_by(|&a, &b| {
        t_stats[b]
            .abs()
            .total_cmp(&t_stats[a].abs())
            .then_with(|| a.cmp(&b))
    });

    let mut romano_wolf_p_values = vec![1.0_f64; k_dim];
    let mut running_max_p = 0.0_f64;
    for step in 0..k_dim {
        let idx = order[step];
        let active = &order[step..];
        let obs_abs_t = t_stats[idx].abs();
        let exceed = boot_abs_t
            .iter()
            .filter(|row| {
                let step_max = active.iter().map(|&j| row[j]).fold(0.0_f64, f64::max);
                step_max >= obs_abs_t
            })
            .count();
        let raw_p = ((exceed + 1) as f64) / ((n_boot + 1) as f64);
        running_max_p = running_max_p.max(raw_p).clamp(0.0, 1.0);
        romano_wolf_p_values[idx] = running_max_p;
    }

    Ok(MultiplierBootstrapResult {
        critical_value,
        std_errors,
        t_stats,
        joint_conf_int,
        romano_wolf_p_values,
        unadjusted_p_values,
        n_boot,
        alpha,
    })
}

// ============================================================================
// 8. DoubleML Omitted-Variable Sensitivity Analysis (Chernozhukov et al. 2022)
// ============================================================================

/// Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022) nuisance sensitivity components
/// for a scalar Neyman-orthogonal DML target parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlSensitivityElements {
    /// Residual outcome variance $\hat{\sigma}^2 = \mathbb{E}_n[(Y - \hat{g}(W))^2]$.
    pub sigma2: f64,
    /// Riesz representer second moment $\hat{\nu}^2 = \mathbb{E}_n[2 m(W; \hat{\alpha}) - \hat{\alpha}(W)^2]$.
    pub nu2: f64,
    /// Mean-zero influence function for $\sigma^2$ (length $n$).
    pub psi_sigma2: Vec<f64>,
    /// Mean-zero influence function for $\nu^2$ (length $n$).
    pub psi_nu2: Vec<f64>,
    /// Estimated Riesz representer evaluations $\hat{\alpha}(W_i)$ (empty or length $n$).
    pub riesz_rep: Vec<f64>,
}

impl DmlSensitivityElements {
    /// Nonparametric maximum bias scale $S = \sqrt{\hat{\sigma}^2 \hat{\nu}^2}$.
    #[must_use]
    pub fn max_bias(&self) -> f64 {
        (self.sigma2 * self.nu2).max(0.0).sqrt()
    }

    /// Delta-method influence function for $S = \sqrt{\sigma^2 \nu^2}$:
    /// $\psi_{S, i} = (\hat{\sigma}^2 \psi_{\nu^2, i} + \hat{\nu}^2 \psi_{\sigma^2, i}) / (2 \hat{S})$.
    #[must_use]
    pub fn psi_max_bias(&self) -> Vec<f64> {
        let s = self.max_bias();
        if s <= 0.0 || !s.is_finite() {
            return vec![0.0_f64; self.psi_sigma2.len()];
        }
        let inv_2s = 0.5 / s;
        self.psi_sigma2
            .iter()
            .zip(self.psi_nu2.iter())
            .map(|(&ps, &pn)| (self.sigma2 * pn + self.nu2 * ps) * inv_2s)
            .collect()
    }
}

fn sensitivity_for_plr(u_resid: &[f64], riesz_rep: Vec<f64>, nu2: f64) -> DmlSensitivityElements {
    let n = u_resid.len();
    let nf = n as f64;
    let sigma2_el: Vec<f64> = u_resid.iter().map(|&u| u * u).collect();
    let sigma2 = if n > 0 {
        sigma2_el.iter().sum::<f64>() / nf
    } else {
        0.0
    };
    let psi_sigma2: Vec<f64> = sigma2_el.into_iter().map(|v| v - sigma2).collect();
    let psi_nu2: Vec<f64> = riesz_rep.iter().map(|&a| nu2 - a * a).collect();
    DmlSensitivityElements {
        sigma2,
        nu2,
        psi_sigma2,
        psi_nu2,
        riesz_rep,
    }
}

fn sensitivity_from_residuals_and_riesz(
    u_resid: &[f64],
    m_alpha: &[f64],
    riesz_rep: Vec<f64>,
) -> DmlSensitivityElements {
    let n = u_resid.len();
    let nf = n as f64;
    let sigma2_el: Vec<f64> = u_resid.iter().map(|&u| u * u).collect();
    let sigma2 = if n > 0 {
        sigma2_el.iter().sum::<f64>() / nf
    } else {
        0.0
    };
    let psi_sigma2: Vec<f64> = sigma2_el.into_iter().map(|v| v - sigma2).collect();

    let nu2_el: Vec<f64> = m_alpha
        .iter()
        .zip(riesz_rep.iter())
        .map(|(&m, &r)| 2.0 * m - r * r)
        .collect();
    let nu2_orth = if n > 0 {
        nu2_el.iter().sum::<f64>() / nf
    } else {
        0.0
    };
    let (nu2, psi_nu2) = if nu2_orth > 0.0 && nu2_orth.is_finite() {
        (nu2_orth, nu2_el.into_iter().map(|v| v - nu2_orth).collect())
    } else {
        let rr2_mean = if n > 0 {
            riesz_rep.iter().map(|&r| r * r).sum::<f64>() / nf
        } else {
            0.0
        };
        (
            rr2_mean,
            riesz_rep.iter().map(|&r| r * r - rr2_mean).collect(),
        )
    };

    DmlSensitivityElements {
        sigma2,
        nu2,
        psi_sigma2,
        psi_nu2,
        riesz_rep,
    }
}

/// Configuration for Chernozhukov et al. (2022) DoubleML omitted-variable sensitivity bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlSensitivityConfig {
    /// Share of residual outcome variance explained by omitted confounders $C_Y^2 \in [0, 1)$
    /// (default `0.03`).
    pub cf_y: f64,
    /// Share of Riesz representer / treatment variation explained by omitted confounders
    /// $C_D^2 \in [0, 1)$ (default `0.03`).
    pub cf_d: f64,
    /// Adversarial correlation between outcome and Riesz-representer confounding components
    /// $\rho \in [-1, 1]$ (default `1.0`).
    pub rho: f64,
    /// Significance level $\alpha \in (0, 1)$ for $(1 - \alpha)$ one-sided confidence bounds
    /// on the partially identified interval (default `0.05`, matching `doubleml` `level = 0.95`).
    pub alpha: f64,
    /// Null hypothesis value $\theta_{\text{null}}$ for robustness values `rv` and `rva`
    /// (default `0.0`).
    pub null_hypothesis: f64,
    /// Optional cluster identifiers (length `n`) for cluster-robust bound standard errors.
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlSensitivityConfig {
    fn default() -> Self {
        Self {
            cf_y: 0.03,
            cf_d: 0.03,
            rho: 1.0,
            alpha: 0.05,
            null_hypothesis: 0.0,
            clusters: None,
        }
    }
}

/// Result of Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022) omitted-variable
/// sensitivity analysis for a Neyman-orthogonal DML estimator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlSensitivityResult {
    /// Original DML point estimate $\hat{\theta}$.
    pub theta: f64,
    /// Original DML standard error $\widehat{\mathrm{SE}}(\hat{\theta})$.
    pub se: f64,
    /// Lower sensitivity point bound $\hat{\theta}_- = \hat{\theta} - C \cdot S$.
    pub theta_lower: f64,
    /// Upper sensitivity point bound $\hat{\theta}_+ = \hat{\theta} + C \cdot S$.
    pub theta_upper: f64,
    /// Asymptotic standard error of the lower bound $\widehat{\mathrm{SE}}(\hat{\theta}_-)$.
    pub se_lower: f64,
    /// Asymptotic standard error of the upper bound $\widehat{\mathrm{SE}}(\hat{\theta}_+)$.
    pub se_upper: f64,
    /// Lower $(1 - \alpha)$ confidence bound $\hat{\theta}_- - z_{1 - \alpha} \widehat{\mathrm{SE}}(\hat{\theta}_-)$.
    pub ci_lower: f64,
    /// Upper $(1 - \alpha)$ confidence bound $\hat{\theta}_+ + z_{1 - \alpha} \widehat{\mathrm{SE}}(\hat{\theta}_+)$.
    pub ci_upper: f64,
    /// Confounding calibration factor $C = |\rho| \sqrt{\mathrm{cf}_y \cdot \mathrm{cf}_d / (1 - \mathrm{cf}_d)}$.
    pub calibration_factor: f64,
    /// Nonparametric maximum bias scale $S = \sqrt{\hat{\sigma}^2 \hat{\nu}^2}$.
    pub max_bias: f64,
    /// Bias bound half-width $C \cdot S$.
    pub bias_bound: f64,
    /// Residual outcome variance $\hat{\sigma}^2$.
    pub sigma2: f64,
    /// Riesz representer second moment $\hat{\nu}^2$.
    pub nu2: f64,
    /// Robustness value $\mathrm{RV} \in [0, 1]$: minimum equal confounding
    /// ($\mathrm{cf}_y = \mathrm{cf}_d = \mathrm{RV}$) bringing the point bound to `null_hypothesis`.
    pub rv: f64,
    /// Significance-adjusted robustness value $\mathrm{RV}_\alpha \in [0, 1]$: minimum equal
    /// confounding bringing the $(1 - \alpha)$ confidence bound to `null_hypothesis`.
    pub rva: f64,
    /// Input outcome confounding strength $\mathrm{cf}_y$.
    pub cf_y: f64,
    /// Input treatment / Riesz confounding strength $\mathrm{cf}_d$.
    pub cf_d: f64,
    /// Input correlation parameter $\rho$.
    pub rho: f64,
    /// Input significance level $\alpha$.
    pub alpha: f64,
    /// Null hypothesis value $\theta_{\text{null}}$.
    pub null_hypothesis: f64,
}

impl DmlSensitivityResult {
    /// Format a human-readable sensitivity summary table matching `doubleml.sensitivity_summary`.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DmlSensitivityResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== DoubleML Sensitivity Analysis ===")?;
        writeln!(
            f,
            "Level: {:.4} | cf_y={:.4}, cf_d={:.4}, rho={:.4}, H0={:.4}",
            1.0 - self.alpha,
            self.cf_y,
            self.cf_d,
            self.rho,
            self.null_hypothesis
        )?;
        writeln!(
            f,
            "Bounds: CI_lower={:.6}, theta_lower={:.6}, theta={:.6}, theta_upper={:.6}, CI_upper={:.6}",
            self.ci_lower, self.theta_lower, self.theta, self.theta_upper, self.ci_upper
        )?;
        write!(
            f,
            "Robustness Values: RV={:.4}%, RVa={:.4}%",
            100.0 * self.rv,
            100.0 * self.rva
        )
    }
}

/// Compute Chernozhukov, Cinelli, Newey, Sharma & Syrgkanis (2022) omitted-variable
/// sensitivity bounds and robustness values (`rv`, `rva`) directly from a Neyman-orthogonal
/// score `(psi, psi_a)` and [`DmlSensitivityElements`] (`sigma2`, `nu2`, `psi_sigma2`, `psi_nu2`).
///
/// Matches `doubleml`'s `sensitivity_analysis()` parameterization (`cf_y`, `cf_d`, `rho`,
/// `level = 1 - alpha`, `null_hypothesis`) and computes exact asymptotic bound standard errors
/// via the joint influence function $\mathrm{IF}_\theta(W) \pm C \cdot \psi_S(W)$ where
/// $\mathrm{IF}_\theta(W) = -\psi(W) / \mathbb{E}_n[\psi_a(W)]$.
///
/// # Errors
///
/// Returns [`SoError`] on invalid sensitivity parameters, dimension mismatches, non-finite
/// inputs, insufficient observations/clusters, or singular score Jacobian $\mathbb{E}_n[\psi_a]$.
pub fn dml_sensitivity_bounds(
    theta: f64,
    psi: &[f64],
    psi_a: &[f64],
    elements: &DmlSensitivityElements,
    config: &DmlSensitivityConfig,
) -> SoResult<DmlSensitivityResult> {
    if !theta.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "dml_sensitivity_bounds theta".to_owned(),
            index: 0,
        });
    }
    let n = psi.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "dml_sensitivity_bounds".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_vec_len("dml_sensitivity_bounds psi_a", psi_a.len(), n)?;
    validate_vec_len(
        "dml_sensitivity_bounds psi_sigma2",
        elements.psi_sigma2.len(),
        n,
    )?;
    validate_vec_len("dml_sensitivity_bounds psi_nu2", elements.psi_nu2.len(), n)?;
    if !elements.riesz_rep.is_empty() {
        validate_vec_len(
            "dml_sensitivity_bounds riesz_rep",
            elements.riesz_rep.len(),
            n,
        )?;
    }

    validate_finite_slice("dml_sensitivity_bounds psi", psi)?;
    validate_finite_slice("dml_sensitivity_bounds psi_a", psi_a)?;
    validate_finite_slice("dml_sensitivity_bounds psi_sigma2", &elements.psi_sigma2)?;
    validate_finite_slice("dml_sensitivity_bounds psi_nu2", &elements.psi_nu2)?;
    validate_finite_slice("dml_sensitivity_bounds riesz_rep", &elements.riesz_rep)?;

    if !elements.sigma2.is_finite() || elements.sigma2 < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "dml_sensitivity_bounds: sigma2 must be finite and non-negative, got {}",
            elements.sigma2
        )));
    }
    if !elements.nu2.is_finite() || elements.nu2 < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "dml_sensitivity_bounds: nu2 must be finite and non-negative, got {}",
            elements.nu2
        )));
    }
    if !config.cf_y.is_finite() || !(0.0..1.0).contains(&config.cf_y) {
        return Err(SoError::InvalidInput(format!(
            "dml_sensitivity_bounds: cf_y must lie in [0, 1), got {}",
            config.cf_y
        )));
    }
    if !config.cf_d.is_finite() || !(0.0..1.0).contains(&config.cf_d) {
        return Err(SoError::InvalidInput(format!(
            "dml_sensitivity_bounds: cf_d must lie in [0, 1), got {}",
            config.cf_d
        )));
    }
    if !config.rho.is_finite() || !(-1.0..=1.0).contains(&config.rho) {
        return Err(SoError::InvalidInput(format!(
            "dml_sensitivity_bounds: rho must lie in [-1, 1], got {}",
            config.rho
        )));
    }
    validate_alpha("dml_sensitivity_bounds", config.alpha)?;
    if !config.null_hypothesis.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "dml_sensitivity_bounds null_hypothesis".to_owned(),
            index: 0,
        });
    }

    let nf = n as f64;
    let j_mean = validate_dml_jacobian_1d(psi_a, "dml_sensitivity_bounds")?;

    let if_theta: Vec<f64> = psi.iter().map(|&p| -p / j_mean).collect();
    let max_bias = elements.max_bias();
    let psi_max_bias = elements.psi_max_bias();

    // Variance quadratic coefficients of (IF_theta +/- c * psi_max_bias):
    // Var(theta +/- c * S) = v_tt +/- 2 * c * v_ts + c^2 * v_ss.
    let (v_tt, v_ts, v_ss) = match config.clusters.as_deref() {
        None => {
            let inv_n2 = 1.0 / (nf * nf);
            let norm_t = so_linalg::l2_norm(&if_theta);
            let norm_s = so_linalg::l2_norm(&psi_max_bias);
            let v_tt = (norm_t / nf).powi(2);
            let v_ss = (norm_s / nf).powi(2);
            let s_ts = match so_linalg::dot(&if_theta, &psi_max_bias) {
                Ok(v) => v,
                Err(SoError::NumericalInstability(_))
                    if so_linalg::inf_norm(&if_theta) <= 1e100
                        && so_linalg::inf_norm(&psi_max_bias) <= 1e100 =>
                {
                    0.0
                }
                Err(err) => return Err(err),
            };
            (v_tt, s_ts * inv_n2, v_ss)
        }
        Some(cl) => {
            validate_vec_len("dml_sensitivity_bounds clusters", cl.len(), n)?;
            let pairs = Mat::from_fn(
                n,
                2,
                |i, j| {
                    if j == 0 { if_theta[i] } else { psi_max_bias[i] }
                },
            );
            let (_, grouped) = so_linalg::group_sum_rows(pairs.as_ref(), cl)?;
            let g = grouped.nrows();
            if g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "dml_sensitivity_bounds clustered variance".to_owned(),
                    required: 2,
                    actual: g,
                });
            }
            let gf = g as f64;
            let scale = (gf / (gf - 1.0)) / (nf * nf);
            let gram = safe_gram_xtx(grouped.as_ref())?;
            (
                gram[(0, 0)] * scale,
                gram[(0, 1)] * scale,
                gram[(1, 1)] * scale,
            )
        }
    };

    let rho_abs = config.rho.abs();
    let calibration_factor = rho_abs
        * ((config.cf_y * config.cf_d) / (1.0 - config.cf_d))
            .max(0.0)
            .sqrt();
    let bias_bound = calibration_factor * max_bias;
    let theta_lower = theta - bias_bound;
    let theta_upper = theta + bias_bound;

    let se = v_tt.max(0.0).sqrt();
    let c = calibration_factor;
    let se_lower = (v_tt - 2.0 * c * v_ts + c * c * v_ss).max(0.0).sqrt();
    let se_upper = (v_tt + 2.0 * c * v_ts + c * c * v_ss).max(0.0).sqrt();

    let z_one_sided = normal_one_sided_crit(config.alpha);
    let ci_lower = theta_lower - z_one_sided * se_lower;
    let ci_upper = theta_upper + z_one_sided * se_upper;

    // Exact closed-form Robustness Value RV: solve |rho| * (r / sqrt(1 - r)) * S = |theta - H0|.
    let delta = (theta - config.null_hypothesis).abs();
    let scale_s = rho_abs * max_bias;
    let rv = if delta <= 0.0 {
        0.0
    } else if scale_s <= 0.0 {
        1.0
    } else {
        let a = delta / scale_s;
        let half_a = 0.5 * a;
        (a / (half_a + half_a.hypot(1.0))).clamp(0.0, 1.0)
    };

    // Exact significance-adjusted Robustness Value RVa via guaranteed bisection on [0, rv].
    let sign_side = if config.null_hypothesis > theta {
        1.0
    } else {
        -1.0
    };
    let margin = |r: f64| -> f64 {
        if r >= 1.0 {
            return f64::NEG_INFINITY;
        }
        let cr = rho_abs * r / (1.0 - r).sqrt();
        let se_r = (v_tt + 2.0 * sign_side * cr * v_ts + cr * cr * v_ss)
            .max(0.0)
            .sqrt();
        delta - cr * max_bias - z_one_sided * se_r
    };
    let rva = if margin(0.0) <= 0.0 {
        0.0
    } else if scale_s <= 0.0 {
        1.0
    } else {
        let mut lo = 0.0_f64;
        let mut hi = rv;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if margin(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (0.5 * (lo + hi)).clamp(0.0, rv)
    };

    Ok(DmlSensitivityResult {
        theta,
        se,
        theta_lower,
        theta_upper,
        se_lower,
        se_upper,
        ci_lower,
        ci_upper,
        calibration_factor,
        max_bias,
        bias_bound,
        sigma2: elements.sigma2,
        nu2: elements.nu2,
        rv,
        rva,
        cf_y: config.cf_y,
        cf_d: config.cf_d,
        rho: config.rho,
        alpha: config.alpha,
        null_hypothesis: config.null_hypothesis,
    })
}

// ============================================================================
// 9. DmlApo (Multi-Valued Discrete Average Potential Outcomes)
// ============================================================================

/// Configuration for [`DmlApo`] (DoubleML Average Potential Outcomes for multi-valued
/// discrete treatments $D \in \{0, 1, \dots, K - 1\}$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlApoConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Number of independent cross-fitting repetitions $S \ge 1$ aggregated via
    /// Chernozhukov et al. (2018) Eq. 3.10 median aggregation (default `1`).
    pub n_rep: usize,
    /// Symmetric propensity clipping / trimming threshold in `(0, 0.5)` (default `0.01`).
    pub trimming_threshold: f64,
    /// Whether to apply Hajek IPW weight normalization (matching `doubleml.DoubleMLAPO`,
    /// default `false`).
    pub normalize_ipw: bool,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster identifiers (length `n`) for cluster-grouped cross-fitting and
    /// cluster-robust orthogonal score standard errors.
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlApoConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            n_rep: 1,
            trimming_threshold: 0.01,
            normalize_ipw: false,
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlApoConfig {
    fn validate(&self, context: &str, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlApoConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        if self.n_rep == 0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: DmlApoConfig::n_rep must be >= 1, got 0"
            )));
        }
        validate_propensity_clip(context, self.trimming_threshold)?;
        validate_alpha(context, self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len(&format!("{context} clusters"), cl.len(), n)?;
            let mut uniq = cl.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() < self.n_folds {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} distinct clusters"),
                    required: self.n_folds,
                    actual: uniq.len(),
                });
            }
        }
        Ok(())
    }
}

fn discrete_strata(d: &[usize]) -> Vec<i32> {
    let mut map: BTreeMap<usize, i32> = BTreeMap::new();
    let mut next_id = 0_i32;
    let mut strata = Vec::with_capacity(d.len());
    for &val in d {
        let code = *map.entry(val).or_insert_with(|| {
            let id = next_id;
            next_id = next_id.saturating_add(1);
            id
        });
        strata.push(code);
    }
    strata
}

fn adjust_apo_propensity(
    m_hat: &[f64],
    treated: &[f64],
    normalize_ipw: bool,
    trimming_threshold: f64,
) -> Vec<f64> {
    if !normalize_ipw {
        return m_hat.to_vec();
    }
    let nf = m_hat.len() as f64;
    let mean_t1: f64 = treated
        .iter()
        .zip(m_hat.iter())
        .map(|(&ti, &mi)| ti / mi)
        .sum::<f64>()
        / nf;
    let mean_t0: f64 = treated
        .iter()
        .zip(m_hat.iter())
        .map(|(&ti, &mi)| (1.0 - ti) / (1.0 - mi))
        .sum::<f64>()
        / nf;
    let min_p = (trimming_threshold * 0.1).max(1e-12);
    treated
        .iter()
        .zip(m_hat.iter())
        .map(|(&ti, &mi)| {
            if ti >= 0.5 {
                (mi * mean_t1).max(min_p)
            } else {
                (1.0 - (1.0 - mi) * mean_t0).clamp(min_p, 1.0 - 1e-12)
            }
        })
        .collect()
}

struct ApoArmContext<'a> {
    y: &'a [f64],
    d: &'a [usize],
    x: MatRef<'a, f64>,
    folds: &'a [Vec<usize>],
    ml_g: &'a dyn RegressorFactory,
    ml_m: &'a dyn ClassifierFactory,
    config: &'a DmlApoConfig,
}

struct ApoArmRepOutput {
    psi_b: Vec<f64>,
    g1_hat: Vec<f64>,
    m_hat_adj: Vec<f64>,
    sensitivity: Option<DmlSensitivityElements>,
}

fn fit_apo_arm_in_rep(
    ctx: &ApoArmContext<'_>,
    treatment_level: usize,
    stream_offset: u64,
    rep_rng: &SoRng,
) -> SoResult<ApoArmRepOutput> {
    let n = ctx.y.len();
    let treated_mask: Vec<bool> = ctx.d.iter().map(|&di| di == treatment_level).collect();
    let not_treated_mask: Vec<bool> = treated_mask.iter().map(|&b| !b).collect();
    let treated_f64: Vec<f64> = treated_mask
        .iter()
        .map(|&b| if b { 1.0 } else { 0.0 })
        .collect();

    let m_hat = cross_fit_classifier(
        ctx.x,
        &treated_f64,
        ctx.folds,
        ctx.ml_m,
        ctx.config.trimming_threshold,
        rep_rng.split_stream(stream_offset).seed_value(),
    )?;
    let m_hat_adj = adjust_apo_propensity(
        &m_hat,
        &treated_f64,
        ctx.config.normalize_ipw,
        ctx.config.trimming_threshold,
    );
    let g1_hat = cross_fit_subset_regressor(
        ctx.x,
        ctx.y,
        Some(&treated_mask),
        ctx.folds,
        ctx.ml_g,
        rep_rng.split_stream(stream_offset + 1).seed_value(),
    )?;

    let psi_b: Vec<f64> = (0..n)
        .map(|i| g1_hat[i] + treated_f64[i] * (ctx.y[i] - g1_hat[i]) / m_hat_adj[i])
        .collect();

    let sensitivity = cross_fit_subset_regressor(
        ctx.x,
        ctx.y,
        Some(&not_treated_mask),
        ctx.folds,
        ctx.ml_g,
        rep_rng.split_stream(stream_offset + 2).seed_value(),
    )
    .ok()
    .map(|g0_hat| {
        let u_resid: Vec<f64> = (0..n)
            .map(|i| ctx.y[i] - treated_f64[i] * g1_hat[i] - (1.0 - treated_f64[i]) * g0_hat[i])
            .collect();
        let m_alpha: Vec<f64> = m_hat_adj.iter().map(|&mi| 1.0 / mi).collect();
        let riesz_rep: Vec<f64> = (0..n).map(|i| treated_f64[i] / m_hat_adj[i]).collect();
        sensitivity_from_residuals_and_riesz(&u_resid, &m_alpha, riesz_rep)
    });

    Ok(ApoArmRepOutput {
        psi_b,
        g1_hat,
        m_hat_adj,
        sensitivity,
    })
}

fn validate_apo_level(context: &str, d: &[usize], level: usize) -> SoResult<()> {
    let n = d.len();
    let n_treated = d.iter().filter(|&&v| v == level).count();
    if n_treated < 4 || n - n_treated < 4 {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} treatment level {level}"),
            required: 4,
            actual: n_treated.min(n - n_treated),
        });
    }
    Ok(())
}

/// DoubleML Average Potential Outcomes (`DmlApo`) estimator for multi-valued discrete
/// treatments $D \in \{0, 1, \dots, K - 1\}$ matching `doubleml.DoubleMLAPO`.
///
/// Uses the cross-fitted Neyman-orthogonal AIPW / IRM potential-outcome score:
/// $$\psi(W; \theta, \eta) = \hat{g}(d_0, X) + \frac{\mathbf{1}(D = d_0)}{\hat{m}_{d_0}(X)}\bigl(Y - \hat{g}(d_0, X)\bigr) - \theta.$$
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlApo;

impl DmlApo {
    /// Estimate the Average Potential Outcome $\theta(d_0) = \mathbb{E}[Y(d_0)]$ for target
    /// discrete treatment level `treatment_level`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient observations in arm `treatment_level`
    /// or its complement, invalid configuration, or nuisance learner failure.
    pub fn fit(
        y: &[f64],
        d: &[usize],
        x: MatRef<'_, f64>,
        treatment_level: usize,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlApoConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlApo::fit", x, y)?;
        validate_vec_len("DmlApo::fit d", d.len(), n)?;
        config.validate("DmlApo::fit", n)?;
        validate_apo_level("DmlApo::fit", d, treatment_level)?;

        let strata = discrete_strata(d);
        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let ctx = ApoArmContext {
                y,
                d,
                x,
                folds: &folds,
                ml_g,
                ml_m,
                config,
            };
            let arm = fit_apo_arm_in_rep(&ctx, treatment_level, 1, &rep_rng)?;
            let psi_a = vec![-1.0_f64; n];
            let mut rep_out =
                solve_scalar_score("DmlApo", psi_a, arm.psi_b, config.clusters.as_deref())?;
            rep_out.sensitivity_elements = arm.sensitivity.map(|s| vec![s]);
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }

    /// Compute the pairwise contrast ATE $\hat{\theta}(d_1) - \hat{\theta}(d_0)$ from two
    /// fitted scalar [`DmlResult`] estimates on the same sample, with exact influence-function
    /// standard error accounting for cross-arm score covariance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if either input is multi-coordinate, sample sizes differ, Jacobians
    /// are singular, or `alpha`/`clusters` are invalid.
    pub fn contrast(
        apo_1: &DmlResult,
        apo_0: &DmlResult,
        alpha: f64,
        clusters: Option<&[usize]>,
    ) -> SoResult<DmlResult> {
        if apo_1.coef.len() != 1 || apo_0.coef.len() != 1 {
            return Err(SoError::InvalidInput(
                "DmlApo::contrast requires two scalar DmlResult estimates (coef.len() == 1)"
                    .to_owned(),
            ));
        }
        let n = apo_1.n_obs;
        validate_vec_len("DmlApo::contrast apo_0 n_obs", apo_0.n_obs, n)?;
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlApo::contrast".to_owned(),
                required: 2,
                actual: n,
            });
        }
        validate_alpha("DmlApo::contrast", alpha)?;
        if let Some(cl) = clusters {
            validate_vec_len("DmlApo::contrast clusters", cl.len(), n)?;
        }
        validate_vec_len("DmlApo::contrast apo_1 psi", apo_1.psi[0].len(), n)?;
        validate_vec_len("DmlApo::contrast apo_1 psi_a", apo_1.psi_a[0].len(), n)?;
        validate_vec_len("DmlApo::contrast apo_0 psi", apo_0.psi[0].len(), n)?;
        validate_vec_len("DmlApo::contrast apo_0 psi_a", apo_0.psi_a[0].len(), n)?;

        let j1 = validate_dml_jacobian_1d(&apo_1.psi_a[0], "DmlApo::contrast apo_1")?;
        let j0 = validate_dml_jacobian_1d(&apo_0.psi_a[0], "DmlApo::contrast apo_0")?;

        let delta = apo_1.estimate() - apo_0.estimate();
        let psi_a = vec![-1.0_f64; n];
        let psi_b: Vec<f64> = apo_1.psi[0]
            .iter()
            .zip(apo_0.psi[0].iter())
            .map(|(&p1, &p0)| delta + (p0 / j0 - p1 / j1))
            .collect();

        let rep = solve_scalar_score("DmlApo::contrast", psi_a, psi_b, clusters)?;
        aggregate_dml_reps(vec![rep], alpha)
    }

    /// Estimate the pairwise contrast ATE $\theta(d_1) - \theta(d_0) = \mathbb{E}[Y(d_1) - Y(d_0)]$
    /// directly across shared cross-fitting folds and `n_rep` repetitions with exact
    /// influence-function SEs and Chernozhukov et al. (2022) sensitivity elements.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `treatment_level_1 == treatment_level_0`, inputs are invalid,
    /// either arm has insufficient observations, or nuisance fitting fails.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical multi-arm contrast signature accepting y, d, x, treatment_level_1, treatment_level_0, learners, and config"
    )]
    pub fn fit_contrast(
        y: &[f64],
        d: &[usize],
        x: MatRef<'_, f64>,
        treatment_level_1: usize,
        treatment_level_0: usize,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlApoConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlApo::fit_contrast", x, y)?;
        validate_vec_len("DmlApo::fit_contrast d", d.len(), n)?;
        config.validate("DmlApo::fit_contrast", n)?;
        if treatment_level_1 == treatment_level_0 {
            return Err(SoError::InvalidInput(format!(
                "DmlApo::fit_contrast requires distinct treatment levels, got {treatment_level_1} vs {treatment_level_0}"
            )));
        }
        validate_apo_level("DmlApo::fit_contrast", d, treatment_level_1)?;
        validate_apo_level("DmlApo::fit_contrast", d, treatment_level_0)?;

        let strata = discrete_strata(d);
        let other_mask: Vec<bool> = d
            .iter()
            .map(|&di| di != treatment_level_1 && di != treatment_level_0)
            .collect();
        let has_other = other_mask.iter().any(|&b| b);

        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let ctx = ApoArmContext {
                y,
                d,
                x,
                folds: &folds,
                ml_g,
                ml_m,
                config,
            };
            let arm1 = fit_apo_arm_in_rep(&ctx, treatment_level_1, 1, &rep_rng)?;
            let arm0 = fit_apo_arm_in_rep(&ctx, treatment_level_0, 10, &rep_rng)?;

            let psi_a = vec![-1.0_f64; n];
            let psi_b: Vec<f64> = arm1
                .psi_b
                .iter()
                .zip(arm0.psi_b.iter())
                .map(|(&b1, &b0)| b1 - b0)
                .collect();
            let mut rep_out = solve_scalar_score(
                "DmlApo::fit_contrast",
                psi_a,
                psi_b,
                config.clusters.as_deref(),
            )?;

            let g_other_opt = if has_other {
                cross_fit_subset_regressor(
                    x,
                    y,
                    Some(&other_mask),
                    &folds,
                    ml_g,
                    rep_rng.split_stream(20).seed_value(),
                )
                .ok()
            } else {
                Some(Vec::new())
            };
            if let Some(g_other) = g_other_opt {
                let u_resid: Vec<f64> = (0..n)
                    .map(|i| {
                        let g_i = if d[i] == treatment_level_1 {
                            arm1.g1_hat[i]
                        } else if d[i] == treatment_level_0 {
                            arm0.g1_hat[i]
                        } else {
                            g_other[i]
                        };
                        y[i] - g_i
                    })
                    .collect();
                let m_alpha: Vec<f64> = arm1
                    .m_hat_adj
                    .iter()
                    .zip(arm0.m_hat_adj.iter())
                    .map(|(&m1, &m0)| 1.0 / m1 + 1.0 / m0)
                    .collect();
                let riesz_rep: Vec<f64> = (0..n)
                    .map(|i| {
                        let t1 = if d[i] == treatment_level_1 { 1.0 } else { 0.0 };
                        let t0 = if d[i] == treatment_level_0 { 1.0 } else { 0.0 };
                        t1 / arm1.m_hat_adj[i] - t0 / arm0.m_hat_adj[i]
                    })
                    .collect();
                rep_out.sensitivity_elements = Some(vec![sensitivity_from_residuals_and_riesz(
                    &u_resid, &m_alpha, riesz_rep,
                )]);
            }
            reps.push(rep_out);
        }

        aggregate_dml_reps(reps, config.alpha)
    }

    /// Jointly estimate Average Potential Outcomes $\bigl(\theta(d_1), \dots, \theta(d_M)\bigr)$
    /// across multiple discrete `treatment_levels` on shared cross-fitting folds, returning a
    /// multi-coordinate [`DmlResult`] with exact joint asymptotic covariance matrix `vcov`
    /// supporting [`DmlResult::multiplier_bootstrap`] and [`DmlResult::sensitivity_analysis`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `treatment_levels` is empty or contains duplicates, inputs are
    /// invalid, any arm has insufficient observations, or nuisance fitting fails.
    pub fn fit_all(
        y: &[f64],
        d: &[usize],
        x: MatRef<'_, f64>,
        treatment_levels: &[usize],
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlApoConfig,
    ) -> SoResult<DmlResult> {
        let (n, _) = validate_x_and_y("DmlApo::fit_all", x, y)?;
        validate_vec_len("DmlApo::fit_all d", d.len(), n)?;
        config.validate("DmlApo::fit_all", n)?;
        let k_levels = treatment_levels.len();
        if k_levels == 0 {
            return Err(SoError::InvalidInput(
                "DmlApo::fit_all requires at least 1 treatment level".to_owned(),
            ));
        }
        for (idx, &lvl) in treatment_levels.iter().enumerate() {
            if treatment_levels[..idx].contains(&lvl) {
                return Err(SoError::InvalidInput(format!(
                    "DmlApo::fit_all received duplicate treatment level {lvl}"
                )));
            }
            validate_apo_level("DmlApo::fit_all", d, lvl)?;
        }

        let strata = discrete_strata(d);
        let nf = n as f64;
        let rep_streams = SoRng::seed(config.seed).split_streams(config.n_rep);
        let mut reps = Vec::with_capacity(config.n_rep);

        for mut rep_rng in rep_streams {
            let folds = build_folds(
                n,
                config.n_folds,
                Some(&strata),
                config.clusters.as_deref(),
                &mut rep_rng,
            )?;
            let ctx = ApoArmContext {
                y,
                d,
                x,
                folds: &folds,
                ml_g,
                ml_m,
                config,
            };

            let mut coef = Vec::with_capacity(k_levels);
            let mut psi = Vec::with_capacity(k_levels);
            let psi_a = vec![vec![-1.0_f64; n]; k_levels];
            let mut psi_b = Vec::with_capacity(k_levels);
            let mut sens_vec = Vec::with_capacity(k_levels);
            let mut all_sens_ok = true;

            for (arm_idx, &lvl) in treatment_levels.iter().enumerate() {
                let offset = 1 + 4 * (arm_idx as u64);
                let arm = fit_apo_arm_in_rep(&ctx, lvl, offset, &rep_rng)?;
                let theta_k = arm.psi_b.iter().sum::<f64>() / nf;
                let psi_k: Vec<f64> = arm.psi_b.iter().map(|&b| b - theta_k).collect();
                coef.push(theta_k);
                psi.push(psi_k);
                psi_b.push(arm.psi_b);
                match arm.sensitivity {
                    Some(s) => sens_vec.push(s),
                    None => all_sens_ok = false,
                }
            }

            let psi_mat = Mat::from_fn(n, k_levels, |i, k| psi[k][i]);
            let vcov = match config.clusters.as_deref() {
                None => {
                    let mut m = safe_gram_xtx(psi_mat.as_ref())?;
                    so_linalg::mat_scal_in_place(1.0 / (nf * nf), m.as_mut())?;
                    m
                }
                Some(cl) => {
                    let (_, grouped) = so_linalg::group_sum_rows(psi_mat.as_ref(), cl)?;
                    let g = grouped.nrows();
                    if g < 2 {
                        return Err(SoError::InsufficientObservations {
                            context: "DmlApo::fit_all clustered variance".to_owned(),
                            required: 2,
                            actual: g,
                        });
                    }
                    let gf = g as f64;
                    let mut m = safe_gram_xtx(grouped.as_ref())?;
                    so_linalg::mat_scal_in_place((gf / (gf - 1.0)) / (nf * nf), m.as_mut())?;
                    m
                }
            };

            let std_error: Vec<f64> = (0..k_levels)
                .map(|k| vcov[(k, k)].max(0.0).sqrt())
                .collect();
            reps.push(SingleRepOutput {
                coef,
                std_error,
                vcov,
                psi,
                psi_a,
                psi_b,
                sensitivity_elements: if all_sens_ok { Some(sens_vec) } else { None },
            });
        }

        aggregate_dml_reps(reps, config.alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_plr_jacobian_dyadic_scaling_zero_ulp_mantissa_invariance() {
        let v_cols = vec![
            vec![1.25, -0.75, 2.5, -1.5, 0.5, -2.25, 1.75, -0.25],
            vec![-0.5, 1.5, -0.75, 2.0, -1.25, 0.25, -1.0, 1.75],
        ];
        let a_cols = vec![
            vec![0.75, -1.25, 1.5, -0.5, 1.25, -1.75, 0.5, -0.75],
            vec![-1.0, 0.5, -1.25, 1.5, -0.75, 1.0, -0.25, 1.25],
        ];
        let y_rhs = vec![2.25, -1.5, 3.0, -0.75, 1.5, -2.5, 0.5, 1.25];

        let (j0, rhs0, _, _) = assemble_plr_jacobian(&y_rhs, &v_cols, &a_cols).unwrap();
        let (theta0, j_inv0) = solve_plr_jacobian(&y_rhs, &v_cols, &a_cols, "base").unwrap();

        // Dyadic scaling D -> 2^200 D, Y -> 2^-150 Y must preserve every mantissa bit (0 ULP).
        let s_d = 2.0_f64.powi(200);
        let s_y = 2.0_f64.powi(-150);
        let v_scaled: Vec<Vec<f64>> = v_cols
            .iter()
            .map(|c| c.iter().map(|&x| x * s_d).collect())
            .collect();
        let a_scaled: Vec<Vec<f64>> = a_cols
            .iter()
            .map(|c| c.iter().map(|&x| x * s_d).collect())
            .collect();
        let y_scaled: Vec<f64> = y_rhs.iter().map(|&x| x * s_y).collect();

        let (j1, rhs1, _, _) = assemble_plr_jacobian(&y_scaled, &v_scaled, &a_scaled).unwrap();
        let (theta1, j_inv1) =
            solve_plr_jacobian(&y_scaled, &v_scaled, &a_scaled, "scaled").unwrap();

        for r in 0..2 {
            assert_eq!(
                ((rhs1[r] / s_d) / s_y).to_bits(),
                rhs0[r].to_bits(),
                "rhs[{r}] mantissa changed under dyadic scaling"
            );
            assert_eq!(
                ((theta1[r] * s_d) / s_y).to_bits(),
                theta0[r].to_bits(),
                "theta[{r}] mantissa changed under dyadic scaling"
            );
            for c in 0..2 {
                assert_eq!(
                    ((j1[(r, c)] / s_d) / s_d).to_bits(),
                    j0[(r, c)].to_bits(),
                    "j_mat[({r}, {c})] mantissa changed under dyadic scaling"
                );
                assert_eq!(
                    (j_inv1[(r, c)] * s_d * s_d).to_bits(),
                    j_inv0[(r, c)].to_bits(),
                    "j_inv[({r}, {c})] mantissa changed under dyadic scaling"
                );
            }
        }

        // Exact reference check (<= 1 ULP): J = -I_2 * (1/2), rhs = -[3/2, -5/2] => theta = [3, -5].
        let v_ref = vec![vec![1.0, 0.0, 1.0, 0.0], vec![0.0, 1.0, 0.0, 1.0]];
        let a_ref = v_ref.clone();
        let y_ref = vec![3.0, -5.0, 3.0, -5.0];
        let (theta_ref, _) = solve_plr_jacobian(&y_ref, &v_ref, &a_ref, "exact_ref").unwrap();
        assert!((theta_ref[0] - 3.0).abs() <= f64::EPSILON * 3.0);
        assert!((theta_ref[1] + 5.0).abs() <= f64::EPSILON * 5.0);
    }

    #[test]
    fn solve_plr_jacobian_18_digit_cancellation_recovers_exact_one() {
        // 18-digit cancellation in y_rhs: sum([1e18, 1.0, -1e18]) == 1.0 exactly.
        let v_cols = vec![vec![1.0, 1.0, 1.0]];
        let a_cols = vec![vec![1.0, 0.0, 0.0]];
        let y_rhs = vec![1e18, 1.0, -1e18];

        let (j_mat, rhs, _, _) = assemble_plr_jacobian(&y_rhs, &v_cols, &a_cols).unwrap();
        assert_eq!(-rhs[0] * 3.0, 1.0);
        assert_eq!(-j_mat[(0, 0)] * 3.0, 1.0);
        let (theta, _) = solve_plr_jacobian(&y_rhs, &v_cols, &a_cols, "cancel_y").unwrap();
        assert_eq!(theta[0], 1.0);

        // 18-digit cancellation in Jacobian column a_cols: sum([1e18, 1.0, -1e18]) == 1.0 exactly.
        let a_cancel = vec![vec![1e18, 1.0, -1e18]];
        let y_unit = vec![1.0, 0.0, 0.0];
        let (j_cancel, rhs_unit, _, _) =
            assemble_plr_jacobian(&y_unit, &v_cols, &a_cancel).unwrap();
        assert_eq!(-j_cancel[(0, 0)] * 3.0, 1.0);
        assert_eq!(-rhs_unit[0] * 3.0, 1.0);
    }

    #[test]
    fn dml_sensitivity_bounds_handles_subnormal_psi_max_bias_at_n512() {
        let n = 512usize;
        let psi_a = vec![-1.0_f64; n];
        let tiny_vec: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1e-170 } else { -1e-170 })
            .collect();
        let elems = DmlSensitivityElements {
            sigma2: 1.0,
            nu2: 1.0,
            psi_sigma2: tiny_vec.clone(),
            psi_nu2: tiny_vec.clone(),
            riesz_rep: vec![1.0; n],
        };
        let cfg = DmlSensitivityConfig::default();

        // Case 1: O(1) score with ~1e-170 psi_max_bias (self-dot of psi_max_bias underflows < 2^-1075 at n = 512).
        let psi_unit: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let res_unit = dml_sensitivity_bounds(2.0, &psi_unit, &psi_a, &elems, &cfg).unwrap();
        let expected_se = 1.0 / (n as f64).sqrt();
        assert!((res_unit.se - expected_se).abs() <= 1e-14);
        assert!((res_unit.se_lower - expected_se).abs() <= 1e-14);
        assert!((res_unit.se_upper - expected_se).abs() <= 1e-14);
        assert!(res_unit.ci_lower.is_finite() && res_unit.ci_upper.is_finite());

        // Case 2: Both score and psi_max_bias at ~1e-170 (cross-dot also underflows < 2^-1075 at n = 512).
        let res_tiny = dml_sensitivity_bounds(2.0, &tiny_vec, &psi_a, &elems, &cfg).unwrap();
        assert!(res_tiny.se.is_finite() && res_tiny.se == 0.0);
        assert!(res_tiny.se_lower.is_finite() && res_tiny.se_upper.is_finite());
        assert!(res_tiny.ci_lower.is_finite() && res_tiny.ci_upper.is_finite());

        // Case 3: Clustered branch (Some(cl)) exercises safe_gram_xtx on nonzero subnormal-square
        // cluster sums (+/-1.28e-168) for both O(1) and ~1e-170 scores.
        let cfg_cl = DmlSensitivityConfig {
            clusters: Some((0..n).map(|i| i % 4).collect()),
            ..DmlSensitivityConfig::default()
        };
        let res_cl_unit = dml_sensitivity_bounds(2.0, &psi_unit, &psi_a, &elems, &cfg_cl).unwrap();
        let expected_cl_se = (1.0_f64 / 3.0).sqrt();
        assert!((res_cl_unit.se - expected_cl_se).abs() <= 1e-14);
        assert!((res_cl_unit.se_lower - expected_cl_se).abs() <= 1e-14);
        assert!((res_cl_unit.se_upper - expected_cl_se).abs() <= 1e-14);
        assert!(res_cl_unit.ci_lower.is_finite() && res_cl_unit.ci_upper.is_finite());

        let res_cl_tiny = dml_sensitivity_bounds(2.0, &tiny_vec, &psi_a, &elems, &cfg_cl).unwrap();
        assert!(res_cl_tiny.se.is_finite() && res_cl_tiny.se == 0.0);
        assert!(res_cl_tiny.se_lower.is_finite() && res_cl_tiny.se_upper.is_finite());
        assert!(res_cl_tiny.ci_lower.is_finite() && res_cl_tiny.ci_upper.is_finite());
    }

    #[test]
    fn dml_plr_shared_fold_determinism_1t_vs_4t_and_svd_ridge_parity() {
        use so_learners::{Predictor, RidgeLearner};
        use so_linalg::{mat_ref_row_major, mat_to_row_major};
        use so_reg::{RidgeFit, RidgeModel};

        struct SvdOnlyRidge(f64);
        struct SvdOnlyRidgePred(RidgeFit);
        impl Predictor for SvdOnlyRidgePred {
            fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
                self.0.predict(x)
            }
        }
        impl RegressorFactory for SvdOnlyRidge {
            fn fit(
                &self,
                x: MatRef<'_, f64>,
                y: &[f64],
                _weights: Option<&[f64]>,
                _seed: u64,
            ) -> SoResult<Box<dyn Predictor>> {
                Ok(Box::new(SvdOnlyRidgePred(RidgeModel::fit(
                    x, y, self.0, true,
                )?)))
            }
        }

        let mut rng = SoRng::seed(202614);
        let n = 360usize;
        let p = 10usize;
        let x = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let x_row_buf = mat_to_row_major(x.as_ref());
        let x_row = mat_ref_row_major(&x_row_buf, n, p).unwrap();

        let d1: Vec<f64> = (0..n)
            .map(|i| 0.5 * x[(i, 0)] - 0.3 * x[(i, 1)] + rng.standard_normal())
            .collect();
        let d2: Vec<f64> = (0..n)
            .map(|i| -0.4 * x[(i, 2)] + 0.3 * x[(i, 3)] + rng.standard_normal())
            .collect();
        let d_mat = Mat::from_fn(n, 2, |i, j| if j == 0 { d1[i] } else { d2[i] });
        let y: Vec<f64> = (0..n)
            .map(|i| {
                2.0 * d1[i] - 1.5 * d2[i] + 1.1 * x[(i, 0)] - 0.7 * x[(i, 1)]
                    + 0.5 * rng.standard_normal()
            })
            .collect();

        let fast_ridge = RidgeLearner {
            lambda: Some(1.0),
            fit_intercept: true,
            ..RidgeLearner::default()
        };
        let svd_ridge = SvdOnlyRidge(1.0);
        let cfg = DmlConfig {
            n_folds: 5,
            n_rep: 1,
            seed: 42,
            ..DmlConfig::default()
        };

        // 1. Exact < 1e-12 parity between fast Cholesky RidgeLearner and pure SVD RidgeModel.
        let r_fast_po = DmlPlr::fit_single(
            &y,
            &d1,
            x.as_ref(),
            &fast_ridge,
            &fast_ridge,
            PlrScore::PartiallingOut,
            &cfg,
        )
        .unwrap();
        let r_svd_po = DmlPlr::fit_single(
            &y,
            &d1,
            x.as_ref(),
            &svd_ridge,
            &svd_ridge,
            PlrScore::PartiallingOut,
            &cfg,
        )
        .unwrap();
        assert!((r_fast_po.coef[0] - r_svd_po.coef[0]).abs() < 1e-12);
        assert!((r_fast_po.std_error[0] - r_svd_po.std_error[0]).abs() < 1e-12);
        assert!((r_fast_po.t_stat[0] - r_svd_po.t_stat[0]).abs() < 1e-12);

        // 2. Row-major vs column-major bit-exact parity.
        let r_fast_row = DmlPlr::fit_single(
            &y,
            &d1,
            x_row,
            &fast_ridge,
            &fast_ridge,
            PlrScore::PartiallingOut,
            &cfg,
        )
        .unwrap();
        assert_eq!(r_fast_po.coef[0].to_bits(), r_fast_row.coef[0].to_bits());
        assert_eq!(
            r_fast_po.std_error[0].to_bits(),
            r_fast_row.std_error[0].to_bits()
        );

        // 3. Bit-exact determinism across 1-thread vs 4-thread Rayon pools (single & multi-treatment,
        //    both PartiallingOut and IvType).
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let (m1_po, m1_iv) = pool1.install(|| {
            (
                DmlPlr::fit(
                    &y,
                    d_mat.as_ref(),
                    x_row,
                    &fast_ridge,
                    &fast_ridge,
                    PlrScore::PartiallingOut,
                    &cfg,
                )
                .unwrap(),
                DmlPlr::fit(
                    &y,
                    d_mat.as_ref(),
                    x_row,
                    &fast_ridge,
                    &fast_ridge,
                    PlrScore::IvType,
                    &cfg,
                )
                .unwrap(),
            )
        });
        let (m4_po, m4_iv) = pool4.install(|| {
            (
                DmlPlr::fit(
                    &y,
                    d_mat.as_ref(),
                    x_row,
                    &fast_ridge,
                    &fast_ridge,
                    PlrScore::PartiallingOut,
                    &cfg,
                )
                .unwrap(),
                DmlPlr::fit(
                    &y,
                    d_mat.as_ref(),
                    x_row,
                    &fast_ridge,
                    &fast_ridge,
                    PlrScore::IvType,
                    &cfg,
                )
                .unwrap(),
            )
        });

        for (a, b) in [(&m1_po, &m4_po), (&m1_iv, &m4_iv)] {
            for k in 0..2 {
                assert_eq!(a.coef[k].to_bits(), b.coef[k].to_bits());
                assert_eq!(a.std_error[k].to_bits(), b.std_error[k].to_bits());
                for (pa, pb) in a.psi[k].iter().zip(b.psi[k].iter()) {
                    assert_eq!(pa.to_bits(), pb.to_bits());
                }
            }
        }
    }
}
