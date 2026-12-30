//! Exact multi-stage stratified Taylor linearization (`svyrecvar`) with finite-population
//! corrections, all 4 [`LonelyPsuPolicy`] rules, post-calibration residualization, BLAS-3
//! flat contiguous aggregation, and AutoInfer 2.0 [`Estimate`]/[`EstimateVec`] interop.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable, validate_finite_slice};
use so_infer::{Estimate, EstimateVec, Sample};
use so_linalg::{
    Mat, MatRef, exact_pow2_scale, gram_xtx, mat_ref_col_major, symmetrize, validate_finite_mat,
};

use crate::design::{CERTAINTY_FPC_TOL, LonelyPsuPolicy, StageIndex, SurveyDesign};
use crate::serde_util::{
    SummaryInput, build_summary, inference_from_vcov, resolve_names, serde_mat,
};

/// Result of complex-survey linearized Taylor inference on a $k$-dimensional estimate vector.
///
/// Retains root-aligned linearized unit scores $Z \in \mathbb{R}^{N \times k}$ so downstream
/// linear contrasts inherit full multi-stage/FPC/lonely-PSU/calibrated Taylor variance, while
/// [`Self::to_estimate`] and [`Self::to_estimate_vec`] bridge cleanly into `so-infer`
/// (`Estimate`, `EstimateVec`, and `compare_inference`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurveyLinearizedInference {
    /// Coordinate display names (length $k$).
    pub names: Vec<String>,
    /// Point estimates $\hat{\theta} \in \mathbb{R}^k$.
    pub estimates: Vec<f64>,
    /// Complex-survey Taylor covariance matrix $\widehat{V}_{\text{svy}} \in \mathbb{R}^{k \times k}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Standard errors $\sqrt{\widehat{V}_{jj}}$.
    pub std_errors: Vec<f64>,
    /// Student-$t$ test statistics $\hat{\theta}_j / \widehat{\text{SE}}_j$.
    pub t_values: Vec<f64>,
    /// Two-sided $p$-values under $t_{\text{df}}$ (or normal when `df == 0`).
    pub p_values: Vec<f64>,
    /// Two-sided $(1 - \alpha)$ confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Exact design degrees of freedom `design.degf()`.
    pub df: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Root-aligned linearized score matrix $Z \in \mathbb{R}^{N \times k}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

impl SurveyLinearizedInference {
    /// Export coordinate `index` as a composable [`so_infer::Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index >= self.estimates.len()`, `sample.n_units() != self.scores.nrows()`,
    /// or `Estimate::from_contributions` validation fails.
    pub fn to_estimate(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.estimates.len() {
            return Err(SoError::InvalidInput(format!(
                "SurveyLinearizedInference::to_estimate: index {index} out of bounds for len {}",
                self.estimates.len()
            )));
        }
        let n = self.scores.nrows();
        if sample.n_units() != n {
            return Err(SoError::DimensionMismatch {
                context: "SurveyLinearizedInference::to_estimate sample".to_owned(),
                expected: n,
                actual: sample.n_units(),
            });
        }
        let col: Vec<f64> = (0..n).map(|i| self.scores[(i, index)]).collect();
        Estimate::from_contributions(
            &sample.rows(),
            self.estimates[index],
            &col,
            self.names[index].clone(),
        )
    }

    /// Export all $k$ coordinates as a composable [`so_infer::EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::to_estimate`] or [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let mut ests = Vec::with_capacity(self.estimates.len());
        for j in 0..self.estimates.len() {
            ests.push(self.to_estimate(sample, j)?);
        }
        EstimateVec::new(ests)?.with_names(self.names.clone())
    }

    /// Evaluate an exact complex-survey linear contrast $c^\top \hat{\theta}$ with full
    /// multi-stage, FPC, lonely-PSU, and post-calibration Taylor variance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `contrast.len() != self.estimates.len()`, contains non-finite
    /// entries, or `design` disagrees with the stored root frame length.
    pub fn linear_contrast(
        &self,
        design: &SurveyDesign,
        contrast: &[f64],
        label: Option<String>,
        alpha: f64,
    ) -> SoResult<Self> {
        let k = self.estimates.len();
        if contrast.len() != k {
            return Err(SoError::DimensionMismatch {
                context: "linear_contrast weights".to_owned(),
                expected: k,
                actual: contrast.len(),
            });
        }
        validate_finite_slice("contrast", contrast)?;
        let n = self.scores.nrows();
        let mut val = 0.0_f64;
        for j in 0..k {
            val += contrast[j] * self.estimates[j];
        }
        let c_scores = Mat::from_fn(n, 1, |i, _| {
            let mut s = 0.0_f64;
            for j in 0..k {
                s += contrast[j] * self.scores[(i, j)];
            }
            s
        });
        let name = label.unwrap_or_else(|| "contrast".to_owned());
        design.infer_linearized(&[val], c_scores.as_ref(), Some(vec![name]), alpha)
    }

    /// Format this linearized survey inference result as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        build_summary(
            "Survey Linearized Inference",
            vec![
                ("Design df".to_owned(), self.df.to_string()),
                ("N (root)".to_owned(), self.scores.nrows().to_string()),
            ],
            &SummaryInput {
                names: &self.names,
                estimates: &self.estimates,
                std_errors: &self.std_errors,
                statistics: &self.t_values,
                p_values: &self.p_values,
                conf_int: &self.conf_int,
            },
            Vec::new(),
        )
    }
}

/// Apply domain mask ($z_i^* = I_i z_i$) and FIFO post-calibration residualization steps
/// to produce a flat column-major working score matrix (`n_obs x k`).
fn prepare_scores(design: &SurveyDesign, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = design.n_obs();
    let k = scores.ncols();
    if scores.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "SurveyDesign::taylor_vcov scores rows".to_owned(),
            expected: n,
            actual: scores.nrows(),
        });
    }
    if k == 0 {
        return Err(SoError::InvalidInput(
            "SurveyDesign::taylor_vcov requires at least 1 score column".to_owned(),
        ));
    }
    validate_finite_mat("scores", scores)?;

    let mask = design.domain_mask();
    let mut z = Mat::from_fn(n, k, |i, j| if mask[i] { scores[(i, j)] } else { 0.0 });

    // Apply stored calibration steps in FIFO order matching R `for (psvar in postStrata)`.
    for step in &design.calibration_steps {
        step.residualize_in_place(&mut z)?;
    }
    Ok(z)
}

/// Compute scale-safe $S^\top S$ from column-major `s_mat` (`g_total x k`), using exact
/// power-of-2 column equilibration only when magnitudes risk `f64` overflow/underflow.
fn gram_from_col_major(s_mat: &mut [f64], g_total: usize, k: usize) -> SoResult<Mat<f64>> {
    let mut col_max = vec![0.0_f64; k];
    let mut needs_scale = false;
    for (j, slot) in col_max.iter_mut().enumerate() {
        let base = j * g_total;
        let mut mx = 0.0_f64;
        for &val in &s_mat[base..base + g_total] {
            let a = val.abs();
            if a > mx {
                mx = a;
            }
        }
        *slot = mx;
        if mx > 0.0 && !(1e-120..=1e120).contains(&mx) {
            needs_scale = true;
        }
    }

    if !needs_scale {
        let s_ref = mat_ref_col_major(s_mat, g_total, k)?;
        let mut v = gram_xtx(s_ref)?;
        symmetrize(&mut v)?;
        return Ok(v);
    }

    let mut scales = vec![1.0_f64; k];
    for j in 0..k {
        if col_max[j] > 0.0 {
            let sc = exact_pow2_scale(col_max[j]);
            scales[j] = sc;
            let inv_sc = 1.0 / sc;
            let base = j * g_total;
            for g in 0..g_total {
                s_mat[base + g] *= inv_sc;
            }
        }
    }
    let s_ref = mat_ref_col_major(s_mat, g_total, k)?;
    let v_scaled = gram_xtx(s_ref)?;
    let mut v = Mat::from_fn(k, k, |i, j| v_scaled[(i, j)] * scales[i] * scales[j]);
    symmetrize(&mut v)?;
    Ok(v)
}

/// Center and scale `s_mat` (`g_total x k`, column-major) in-place for one stage call,
/// applying FPC $1 - f_h$ and all 4 [`LonelyPsuPolicy`] rules.
///
/// Crucially computes `bar_z_grand` over ALL PSU totals BEFORE zeroing certainty (`f_h == 1`)
/// rows, matching R `svyCprod` verbatim.
fn center_and_scale_stage_buffer(
    s_mat: &mut [f64],
    g_total: usize,
    k: usize,
    strata_meta: &[(usize, usize, f64)], // (local_start, local_end, f_h)
    policy: LonelyPsuPolicy,
) -> SoResult<()> {
    let h_count = strata_meta.len();
    if g_total == 0 || h_count == 0 {
        return Ok(());
    }

    // 1. Compute grand PSU mean over ALL PSUs at this stage BEFORE zeroing certainty rows!
    let mut bar_z_grand = vec![0.0_f64; k];
    if policy == LonelyPsuPolicy::Adjust {
        let inv_g = 1.0 / (g_total as f64);
        for (j, mean_slot) in bar_z_grand.iter_mut().enumerate() {
            let base = j * g_total;
            let sum: f64 = s_mat[base..base + g_total].iter().copied().sum();
            *mean_slot = sum * inv_g;
        }
    }

    // 2. Count lonely strata (n_h == 1 and non-certainty 1 - f_h >= 1e-7).
    let mut n_lonely = 0usize;
    for &(loc_start, loc_end, f_h) in strata_meta {
        let n_h = loc_end - loc_start;
        if n_h == 1 && (1.0 - f_h) >= CERTAINTY_FPC_TOL {
            n_lonely += 1;
        }
    }

    if n_lonely > 0 {
        match policy {
            LonelyPsuPolicy::Fail => {
                return Err(SoError::InsufficientObservations {
                    context: "lonely PSU encountered in non-certainty survey stratum (set LonelyPsuPolicy to Certainty, Adjust, or Average to override)".to_owned(),
                    required: 2,
                    actual: 1,
                });
            }
            LonelyPsuPolicy::Average => {
                if h_count <= n_lonely {
                    return Err(SoError::InsufficientObservations {
                        context:
                            "LonelyPsuPolicy::Average requires at least one non-lonely stratum"
                                .to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
            }
            LonelyPsuPolicy::Certainty | LonelyPsuPolicy::Adjust => {}
        }
    }

    let avg_mult = if policy == LonelyPsuPolicy::Average && n_lonely > 0 {
        (h_count as f64) / ((h_count - n_lonely) as f64)
    } else {
        1.0
    };

    // 3. In-place stratum centering and scaling.
    for &(loc_start, loc_end, f_h) in strata_meta {
        let n_h = loc_end - loc_start;
        let one_minus_f = 1.0 - f_h;
        if one_minus_f < CERTAINTY_FPC_TOL {
            // Case A: certainty stratum contributes exact 0 at this stage.
            for j in 0..k {
                let base = j * g_total;
                for g in loc_start..loc_end {
                    s_mat[base + g] = 0.0;
                }
            }
        } else if n_h >= 2 {
            // Case B: regular stratum with n_h >= 2 PSUs.
            let inv_nh = 1.0 / (n_h as f64);
            let alpha_h = one_minus_f * (n_h as f64) / ((n_h - 1) as f64) * avg_mult;
            let sqrt_alpha = alpha_h.sqrt();
            for j in 0..k {
                let base = j * g_total;
                let mut sum = 0.0_f64;
                for g in loc_start..loc_end {
                    sum += s_mat[base + g];
                }
                let mean_hj = sum * inv_nh;
                for g in loc_start..loc_end {
                    s_mat[base + g] = (s_mat[base + g] - mean_hj) * sqrt_alpha;
                }
            }
        } else {
            // Case C: lonely PSU (n_h == 1, 1 - f_h >= 1e-7).
            match policy {
                LonelyPsuPolicy::Certainty | LonelyPsuPolicy::Average => {
                    for j in 0..k {
                        s_mat[j * g_total + loc_start] = 0.0;
                    }
                }
                LonelyPsuPolicy::Adjust => {
                    let sqrt_alpha = one_minus_f.sqrt();
                    for (j, &grand_j) in bar_z_grand.iter().enumerate() {
                        let idx = j * g_total + loc_start;
                        s_mat[idx] = (s_mat[idx] - grand_j) * sqrt_alpha;
                    }
                }
                LonelyPsuPolicy::Fail => {}
            }
        }
    }

    Ok(())
}

/// Scatter root score rows at stage 0 (full frame) into flat column-major `s_mat` (`G_1 x k`)
/// using 4-column tiling so `psu_code[i]` is read once per 4 columns.
fn scatter_stage0(z: &Mat<f64>, stage0: &StageIndex) -> Vec<f64> {
    let n = z.nrows();
    let k = z.ncols();
    let g_total = stage0.n_clusters;
    let psu = &stage0.psu_code;
    let mut s_mat = vec![0.0_f64; g_total * k];

    let mut j = 0usize;
    while j + 4 <= k {
        let b0 = j * g_total;
        let b1 = (j + 1) * g_total;
        let b2 = (j + 2) * g_total;
        let b3 = (j + 3) * g_total;
        for i in 0..n {
            let g = psu[i] as usize;
            s_mat[b0 + g] += z[(i, j)];
            s_mat[b1 + g] += z[(i, j + 1)];
            s_mat[b2 + g] += z[(i, j + 2)];
            s_mat[b3 + g] += z[(i, j + 3)];
        }
        j += 4;
    }
    while j < k {
        let base = j * g_total;
        for i in 0..n {
            let g = psu[i] as usize;
            s_mat[base + g] += z[(i, j)];
        }
        j += 1;
    }
    s_mat
}

/// Recursive multi-stage `svyrecvar` returning the full $k \times k$ covariance matrix.
fn rec_stage_vcov(
    design: &SurveyDesign,
    stage_idx: usize,
    strata_ids: &[usize],
    z: &Mat<f64>,
) -> SoResult<Mat<f64>> {
    let k = z.ncols();
    let stage = &design.stages[stage_idx];

    let (mut s_mat, g_total, strata_meta) = if stage_idx == 0 {
        let s_mat = scatter_stage0(z, stage);
        let meta: Vec<(usize, usize, f64)> = (0..stage.n_strata)
            .map(|h| {
                (
                    stage.stratum_psu_offsets[h],
                    stage.stratum_psu_offsets[h + 1],
                    stage.fpc_fraction[h],
                )
            })
            .collect();
        (s_mat, stage.n_clusters, meta)
    } else {
        // Compute local contiguous offsets for the subset of strata belonging to one parent cluster.
        let mut g_total = 0usize;
        let mut strata_meta = Vec::with_capacity(strata_ids.len());
        let mut global_to_local_base = Vec::with_capacity(strata_ids.len());
        for &h in strata_ids {
            let g_start = stage.stratum_psu_offsets[h];
            let g_end = stage.stratum_psu_offsets[h + 1];
            let n_h = g_end - g_start;
            strata_meta.push((g_total, g_total + n_h, stage.fpc_fraction[h]));
            global_to_local_base.push((h, g_start, g_total));
            g_total += n_h;
        }
        let mut s_mat = vec![0.0_f64; g_total * k];
        for &(h, g_start, loc_base) in &global_to_local_base {
            for &row_i in &stage.rows_by_stratum[h] {
                let loc_g = loc_base + (stage.psu_code[row_i] as usize - g_start);
                for j in 0..k {
                    s_mat[j * g_total + loc_g] += z[(row_i, j)];
                }
            }
        }
        (s_mat, g_total, strata_meta)
    };

    center_and_scale_stage_buffer(&mut s_mat, g_total, k, &strata_meta, design.lonely_psu())?;
    let mut vcov = gram_from_col_major(&mut s_mat, g_total, k)?;

    // Multi-stage recursion: add f_{h,s} * sum_{c in C_{h,s}} V(U_{h,c}, s + 1).
    if stage_idx + 1 < design.stages.len() {
        for &h in strata_ids {
            let f_h = stage.fpc_fraction[h];
            if f_h > 0.0 {
                let c_start = stage.stratum_psu_offsets[h];
                let c_end = stage.stratum_psu_offsets[h + 1];
                for child_strata in &stage.child_strata_by_cluster[c_start..c_end] {
                    if !child_strata.is_empty() {
                        let v_child = rec_stage_vcov(design, stage_idx + 1, child_strata, z)?;
                        for r in 0..k {
                            for col in 0..k {
                                vcov[(r, col)] += f_h * v_child[(r, col)];
                            }
                        }
                    }
                }
            }
        }
        symmetrize(&mut vcov)?;
    }

    Ok(vcov)
}

/// Recursive multi-stage `svyrecvar` computing ONLY the diagonal variance vector (length $k$)
/// in $O(G k)$ time instead of $O(G k^2)$ — used by `svy_km` across many event times.
fn rec_stage_var_diag(
    design: &SurveyDesign,
    stage_idx: usize,
    strata_ids: &[usize],
    z: &Mat<f64>,
) -> SoResult<Vec<f64>> {
    let k = z.ncols();
    let stage = &design.stages[stage_idx];

    let (mut s_mat, g_total, strata_meta) = if stage_idx == 0 {
        let s_mat = scatter_stage0(z, stage);
        let meta: Vec<(usize, usize, f64)> = (0..stage.n_strata)
            .map(|h| {
                (
                    stage.stratum_psu_offsets[h],
                    stage.stratum_psu_offsets[h + 1],
                    stage.fpc_fraction[h],
                )
            })
            .collect();
        (s_mat, stage.n_clusters, meta)
    } else {
        let mut g_total = 0usize;
        let mut strata_meta = Vec::with_capacity(strata_ids.len());
        let mut global_to_local_base = Vec::with_capacity(strata_ids.len());
        for &h in strata_ids {
            let g_start = stage.stratum_psu_offsets[h];
            let g_end = stage.stratum_psu_offsets[h + 1];
            let n_h = g_end - g_start;
            strata_meta.push((g_total, g_total + n_h, stage.fpc_fraction[h]));
            global_to_local_base.push((h, g_start, g_total));
            g_total += n_h;
        }
        let mut s_mat = vec![0.0_f64; g_total * k];
        for &(h, g_start, loc_base) in &global_to_local_base {
            for &row_i in &stage.rows_by_stratum[h] {
                let loc_g = loc_base + (stage.psu_code[row_i] as usize - g_start);
                for j in 0..k {
                    s_mat[j * g_total + loc_g] += z[(row_i, j)];
                }
            }
        }
        (s_mat, g_total, strata_meta)
    };

    center_and_scale_stage_buffer(&mut s_mat, g_total, k, &strata_meta, design.lonely_psu())?;
    let mut diag = vec![0.0_f64; k];
    for (j, diag_slot) in diag.iter_mut().enumerate() {
        let base = j * g_total;
        let ss: f64 = s_mat[base..base + g_total].iter().map(|&v| v * v).sum();
        *diag_slot = ss;
    }

    if stage_idx + 1 < design.stages.len() {
        for &h in strata_ids {
            let f_h = stage.fpc_fraction[h];
            if f_h > 0.0 {
                let c_start = stage.stratum_psu_offsets[h];
                let c_end = stage.stratum_psu_offsets[h + 1];
                for child_strata in &stage.child_strata_by_cluster[c_start..c_end] {
                    if !child_strata.is_empty() {
                        let d_child = rec_stage_var_diag(design, stage_idx + 1, child_strata, z)?;
                        for (dst, &src) in diag.iter_mut().zip(d_child.iter()) {
                            *dst += f_h * src;
                        }
                    }
                }
            }
        }
    }

    Ok(diag)
}

impl SurveyDesign {
    /// Compute the exact multi-stage stratified Horvitz–Thompson Taylor covariance matrix
    /// (`svyrecvar`) for a root-aligned $N \times k$ weighted score matrix `scores`.
    ///
    /// Automatically applies the active domain indicator mask (`subset_domain`) and any
    /// stored post-calibration residualization steps (`post_stratify`, `rake`, `calibrate_greg`)
    /// in FIFO order before multi-stage variance recursion.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `scores` dimensions mismatch `self.n_obs()`, contains non-finite
    /// values, or encounters a lonely PSU under [`LonelyPsuPolicy::Fail`] / degenerate [`LonelyPsuPolicy::Average`].
    pub fn taylor_vcov(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let z = prepare_scores(self, scores)?;
        let stage0_strata: Vec<usize> = (0..self.stages[0].n_strata).collect();
        rec_stage_vcov(self, 0, &stage0_strata, &z)
    }

    /// Compute only the diagonal variance vector of [`Self::taylor_vcov`] in $O(N k + G k)$ time.
    ///
    /// # Errors
    ///
    /// Propagates all validation and lonely-PSU errors of [`Self::taylor_vcov`].
    pub(crate) fn taylor_var_diag(&self, scores: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let z = prepare_scores(self, scores)?;
        let stage0_strata: Vec<usize> = (0..self.stages[0].n_strata).collect();
        rec_stage_var_diag(self, 0, &stage0_strata, &z)
    }

    /// Compute full complex-survey Taylor inference (covariance, standard errors, Student-$t$
    /// statistics, $p$-values, and confidence intervals) for arbitrary point estimates `values`
    /// paired with their root-aligned linearized score matrix `scores` ($N \times k$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if dimensions mismatch, inputs are non-finite, `alpha` is outside
    /// `(0, 1)`, or [`Self::taylor_vcov`] fails.
    pub fn infer_linearized(
        &self,
        values: &[f64],
        scores: MatRef<'_, f64>,
        names: Option<Vec<String>>,
        alpha: f64,
    ) -> SoResult<SurveyLinearizedInference> {
        let k = values.len();
        if k == 0 {
            return Err(SoError::InvalidInput(
                "SurveyDesign::infer_linearized requires at least 1 estimate".to_owned(),
            ));
        }
        validate_finite_slice("values", values)?;
        if scores.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "SurveyDesign::infer_linearized scores columns".to_owned(),
                expected: k,
                actual: scores.ncols(),
            });
        }
        let resolved_names = resolve_names(names, k, "theta_")?;
        let vcov = self.taylor_vcov(scores)?;
        let df = self.degf();
        let df_opt = if df > 0 { Some(df as f64) } else { None };
        let (std_errors, t_values, p_values, conf_int) =
            inference_from_vcov(values, &vcov, df_opt, alpha)?;

        Ok(SurveyLinearizedInference {
            names: resolved_names,
            estimates: values.to_vec(),
            vcov,
            std_errors,
            t_values,
            p_values,
            conf_int,
            df,
            alpha,
            scores: scores.to_owned_mat(),
        })
    }
}
