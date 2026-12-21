//! Shared internal numerical, cross-fitting, linear-algebra, and inference helpers
//! for `so-causal`.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, VcovKind, validate_finite_slice, validate_non_empty,
};
use so_dist::{ChiSquared, ContinuousDist, Normal, StudentT};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, mat_from_row_major,
    mat_to_row_major, mat_vec_mul, validate_finite_mat,
};
use so_reg::{ClusterSpec, VcovRequest, compute_sandwich_vcov};

type FoldPredResult = SoResult<Vec<(usize, f64)>>;

/// Serde helper for owned [`Mat<f64>`] fields.
pub(crate) mod serde_mat {
    use super::*;

    pub(crate) fn serialize<S>(mat: &Mat<f64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = (mat.nrows(), mat.ncols(), mat_to_row_major(mat.as_ref()));
        payload.serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Mat<f64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let (nrows, ncols, data) = <(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        mat_from_row_major(&data, nrows, ncols).map_err(serde::de::Error::custom)
    }
}

/// Validate slice length against expected observation count.
pub(crate) fn validate_vec_len(context: &str, actual: usize, expected: usize) -> SoResult<()> {
    if actual != expected {
        return Err(SoError::DimensionMismatch {
            context: context.to_owned(),
            expected,
            actual,
        });
    }
    Ok(())
}

/// Validate finite `x` and `y` with non-empty rows and matching length.
pub(crate) fn validate_x_and_y(
    context: &str,
    x: MatRef<'_, f64>,
    y: &[f64],
) -> SoResult<(usize, usize)> {
    let n = x.nrows();
    let p = x.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: feature matrix must be non-empty, got {n}x{p}"
        )));
    }
    validate_vec_len(&format!("{context} y"), y.len(), n)?;
    validate_finite_mat(&format!("{context} x"), x)?;
    validate_finite_slice(&format!("{context} y"), y)?;
    Ok((n, p))
}

/// Validate that every entry of a binary indicator slice is finite and equals `0.0` or `1.0`.
pub(crate) fn validate_binary_slice(context: &str, vals: &[f64]) -> SoResult<()> {
    validate_non_empty(context, vals)?;
    validate_finite_slice(context, vals)?;
    for (idx, &v) in vals.iter().enumerate() {
        if (v - 0.0).abs() > 1e-12 && (v - 1.0).abs() > 1e-12 {
            return Err(SoError::InvalidInput(format!(
                "{context}: expected binary 0/1 values, got {v} at index {idx}"
            )));
        }
    }
    Ok(())
}

/// Validate significance level `alpha` strictly inside `(0, 1)`.
pub(crate) fn validate_alpha(context: &str, alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: format!("{context} alpha"),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Validate propensity clipping margin strictly inside `(0, 0.5)`.
pub(crate) fn validate_propensity_clip(context: &str, clip: f64) -> SoResult<()> {
    if !clip.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: format!("{context} propensity_clip"),
            index: 0,
        });
    }
    if clip <= 0.0 || clip >= 0.5 {
        return Err(SoError::InvalidInput(format!(
            "{context}: propensity_clip must lie strictly in (0, 0.5), got {clip}"
        )));
    }
    Ok(())
}

/// Extract selected rows of matrix `x` into a fresh column-major owned matrix using
/// layout-aware cache-tiled streaming.
pub(crate) fn subset_mat(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let n_src = x.nrows();
    let n_sub = rows.len();
    let p = x.ncols();
    if n_sub == 0 || p == 0 || n_src == 0 {
        return Mat::<f64>::zeros(n_sub, p);
    }
    let mut out = Mat::<f64>::zeros(n_sub, p);
    if let Some(dst) = out.try_as_col_major_slice_mut() {
        if let Some((src, cs)) = x.try_strided_col_major() {
            for (j, d_col) in dst.chunks_exact_mut(n_sub).enumerate() {
                let s_col = &src[j * cs..j * cs + n_src];
                for (d_slot, &r) in d_col.iter_mut().zip(rows.iter()) {
                    *d_slot = s_col[r];
                }
            }
            return out;
        }
        if let Some((src, rs)) = x.try_strided_row_major() {
            const ROW_TILE: usize = 64;
            const COL_TILE: usize = 16;
            let mut tile = [0.0_f64; ROW_TILE * COL_TILE];
            let mut r0 = 0usize;
            while r0 < n_sub {
                let r1 = (r0 + ROW_TILE).min(n_sub);
                let row_slice = &rows[r0..r1];
                let mut j0 = 0usize;
                while j0 < p {
                    let j1 = (j0 + COL_TILE).min(p);
                    let cb = j1 - j0;
                    for (lr, &r) in row_slice.iter().enumerate() {
                        let s_row = &src[r * rs + j0..r * rs + j1];
                        tile[lr * cb..lr * cb + cb].copy_from_slice(s_row);
                    }
                    for lc in 0..cb {
                        let d_col = &mut dst[(j0 + lc) * n_sub + r0..(j0 + lc) * n_sub + r1];
                        for (lr, d_slot) in d_col.iter_mut().enumerate() {
                            *d_slot = tile[lr * cb + lc];
                        }
                    }
                    j0 = j1;
                }
                r0 = r1;
            }
            return out;
        }
    }
    Mat::from_fn(n_sub, p, |i, j| x[(rows[i], j)])
}

/// Extract selected entries of slice `v`.
pub(crate) fn subset_slice(v: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&idx| v[idx]).collect()
}

/// Horizontally stack two matrices with identical row counts.
pub(crate) fn hstack_mats(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.nrows() != b.nrows() {
        return Err(SoError::DimensionMismatch {
            context: "hstack_mats rows".to_owned(),
            expected: a.nrows(),
            actual: b.nrows(),
        });
    }
    let pa = a.ncols();
    let pb = b.ncols();
    Ok(Mat::from_fn(a.nrows(), pa + pb, |i, j| {
        if j < pa { a[(i, j)] } else { b[(i, j - pa)] }
    }))
}

/// Append a single column slice to the right of matrix `x`.
pub(crate) fn append_col(x: MatRef<'_, f64>, col: &[f64]) -> Mat<f64> {
    let p = x.ncols();
    Mat::from_fn(
        x.nrows(),
        p + 1,
        |i, j| {
            if j < p { x[(i, j)] } else { col[i] }
        },
    )
}

/// Compute quadratic form $v^\top M v$, mapping benign subnormal underflow (`< 2^-1075`)
/// to `0.0` while propagating genuine overflow and non-finite/dimension errors.
pub(crate) fn quad_form(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    match so_linalg::quad_form(v, m) {
        Ok(val) => Ok(val),
        Err(SoError::NumericalInstability(_))
            if so_linalg::inf_norm(v) <= 1e80 && so_linalg::mat_max_abs(m)? <= 1e80 =>
        {
            Ok(0.0)
        }
        Err(err) => Err(err),
    }
}

/// Compute $X^\top X$, falling back on benign subnormal underflow (`< 2^-1075`) to exact
/// column norms and bounded off-diagonal inner products while propagating genuine overflows.
pub(crate) fn safe_gram_xtx(x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    match so_linalg::gram_xtx(x) {
        Ok(g) => Ok(g),
        Err(SoError::NumericalInstability(_)) if so_linalg::mat_max_abs(x)? <= 1e100 => {
            let (n, p) = (x.nrows(), x.ncols());
            let mut cols = Vec::with_capacity(p);
            for j in 0..p {
                let col = x.col(j).map_err(so_linalg::map_error)?;
                let v: Vec<f64> = if let Some(slice) = col.try_as_col_major_slice() {
                    slice.to_vec()
                } else {
                    (0..n).map(|i| col[(i, 0)]).collect()
                };
                cols.push(v);
            }
            let mut out = Mat::<f64>::zeros(p, p);
            for i in 0..p {
                let ni = so_linalg::l2_norm(&cols[i]);
                out[(i, i)] = ni * ni;
                for j in (i + 1)..p {
                    let dij = match so_linalg::dot(&cols[i], &cols[j]) {
                        Ok(v) => v,
                        Err(SoError::NumericalInstability(_)) => 0.0,
                        Err(err) => return Err(err),
                    };
                    out[(i, j)] = dij;
                    out[(j, i)] = dij;
                }
            }
            Ok(out)
        }
        Err(err) => Err(err),
    }
}

/// Two-sided standard normal critical value $z_{1 - \alpha / 2}$.
pub(crate) fn normal_crit(alpha: f64) -> f64 {
    Normal::standard().ppf(1.0 - 0.5 * alpha)
}

/// One-sided standard normal critical value $z_{1 - \alpha}$.
pub(crate) fn normal_one_sided_crit(alpha: f64) -> f64 {
    Normal::standard().ppf(1.0 - alpha)
}

/// Two-sided standard normal p-value $2 \bar{\Phi}(|z|)$.
pub(crate) fn normal_two_sided_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 0.0;
    }
    (2.0 * Normal::standard().sf(z.abs())).clamp(0.0, 1.0)
}

/// Two-sided Student-$t$ p-value with `df > 0` degrees of freedom.
pub(crate) fn student_t_two_sided_p(t_stat: f64, df: f64) -> SoResult<f64> {
    if !t_stat.is_finite() {
        return Ok(0.0);
    }
    let dist = StudentT::new(df)?;
    Ok((2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0))
}

/// Two-sided Student-$t$ critical value $t_{\text{df}, 1 - \alpha / 2}$.
pub(crate) fn student_t_crit(alpha: f64, df: f64) -> SoResult<f64> {
    let dist = StudentT::new(df)?;
    Ok(dist.ppf(1.0 - 0.5 * alpha))
}

/// Upper-tail $\chi^2_{\text{df}}$ survival p-value.
pub(crate) fn chi2_sf(stat: f64, df: f64) -> SoResult<f64> {
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Numerically stable logistic sigmoid $\sigma(x) = 1 / (1 + e^{-x})$.
#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Clipped logit $\ln(p / (1 - p))$ with probability clamped to `[eps, 1 - eps]`.
#[inline]
pub(crate) fn logit_clipped(p: f64, eps: f64) -> f64 {
    let pc = p.clamp(eps, 1.0 - eps);
    (pc / (1.0 - pc)).ln()
}

/// Exact empirical median of a non-empty slice (sorts in place).
pub(crate) fn median_in_place(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let m = vals.len();
    if m == 0 {
        return 0.0;
    }
    if m.is_multiple_of(2) {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    } else {
        vals[m / 2]
    }
}

/// Empirical sample mean of a non-empty slice.
pub(crate) fn mean_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f64>() / (vals.len() as f64)
}

/// Build deterministic K-fold cross-fitting splits supporting optional stratification
/// and cluster-grouped cross-fitting.
pub(crate) fn build_folds(
    n: usize,
    n_folds: usize,
    strata: Option<&[i32]>,
    clusters: Option<&[usize]>,
    rng: &mut SoRng,
) -> SoResult<Vec<Vec<usize>>> {
    if n_folds < 2 {
        return Err(SoError::InvalidInput(format!(
            "cross-fitting requires n_folds >= 2, got {n_folds}"
        )));
    }
    if let Some(cl) = clusters {
        validate_vec_len("clusters", cl.len(), n)?;
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &gid) in cl.iter().enumerate() {
            groups.entry(gid).or_default().push(idx);
        }
        let n_clusters = groups.len();
        if n_clusters < n_folds {
            return Err(SoError::InsufficientObservations {
                context: "cluster-grouped cross-fitting (distinct clusters)".to_owned(),
                required: n_folds,
                actual: n_clusters,
            });
        }
        let mut cluster_vecs: Vec<Vec<usize>> = groups.into_values().collect();
        rng.shuffle(&mut cluster_vecs);
        let mut folds: Vec<Vec<usize>> = (0..n_folds).map(|_| Vec::new()).collect();
        for (idx, rows) in cluster_vecs.into_iter().enumerate() {
            folds[idx % n_folds].extend(rows);
        }
        for fold in &mut folds {
            fold.sort_unstable();
        }
        return Ok(folds);
    }

    if let Some(s) = strata {
        validate_vec_len("strata", s.len(), n)?;
        if let Ok(folds) = rng.stratified_kfold_indices(s, n_folds) {
            return Ok(folds);
        }
    }
    rng.kfold_indices(n, n_folds)
}

/// Cross-fit a continuous [`RegressorFactory`] across `folds`, optionally restricting
/// training observations within each fold to rows where `train_mask[i] == true`.
/// Predictions are always returned for all `n` observations.
pub(crate) fn cross_fit_subset_regressor(
    x: MatRef<'_, f64>,
    y: &[f64],
    train_mask: Option<&[bool]>,
    folds: &[Vec<usize>],
    learner: &dyn RegressorFactory,
    seed: u64,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let fold_seeds = SoRng::seed(seed).split_streams(folds.len());

    let fold_results: Vec<FoldPredResult> = folds
        .iter()
        .zip(fold_seeds.iter())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(val_rows, fold_rng)| {
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n)
                .filter(|&i| !is_val[i] && train_mask.is_none_or(|m| m[i]))
                .collect();
            if train_rows.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "cross-fitting regressor training fold".to_owned(),
                    required: 2,
                    actual: train_rows.len(),
                });
            }
            let x_tr = subset_mat(x, &train_rows);
            let y_tr = subset_slice(y, &train_rows);
            let fitted = learner.fit(x_tr.as_ref(), &y_tr, None, fold_rng.seed_value())?;
            let x_val = subset_mat(x, val_rows);
            let preds = fitted.predict(x_val.as_ref())?;
            Ok(val_rows.iter().copied().zip(preds).collect())
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    for res in fold_results {
        for (idx, val) in res? {
            out[idx] = val;
        }
    }
    Ok(out)
}

/// Cross-fit a continuous [`RegressorFactory`] on all training rows per fold.
pub(crate) fn cross_fit_regressor(
    x: MatRef<'_, f64>,
    y: &[f64],
    folds: &[Vec<usize>],
    learner: &dyn RegressorFactory,
    seed: u64,
) -> SoResult<Vec<f64>> {
    cross_fit_subset_regressor(x, y, None, folds, learner, seed)
}

/// Cross-fit a binary [`ClassifierFactory`] across `folds`, optionally restricting
/// training rows to `train_mask`, clipping predicted probabilities to `[clip, 1 - clip]`.
pub(crate) fn cross_fit_subset_classifier(
    x: MatRef<'_, f64>,
    y: &[f64],
    train_mask: Option<&[bool]>,
    folds: &[Vec<usize>],
    learner: &dyn ClassifierFactory,
    clip: f64,
    seed: u64,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let fold_seeds = SoRng::seed(seed).split_streams(folds.len());

    let fold_results: Vec<FoldPredResult> = folds
        .iter()
        .zip(fold_seeds.iter())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(val_rows, fold_rng)| {
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n)
                .filter(|&i| !is_val[i] && train_mask.is_none_or(|m| m[i]))
                .collect();
            if train_rows.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "cross-fitting classifier training fold".to_owned(),
                    required: 2,
                    actual: train_rows.len(),
                });
            }
            let y_tr = subset_slice(y, &train_rows);
            let n_pos = y_tr.iter().filter(|&&v| v >= 0.5).count();
            if n_pos == 0 || n_pos == y_tr.len() {
                let const_p = ((n_pos as f64) / (y_tr.len() as f64)).clamp(clip, 1.0 - clip);
                return Ok(val_rows.iter().map(|&idx| (idx, const_p)).collect());
            }
            let x_tr = subset_mat(x, &train_rows);
            let fitted = learner.fit(x_tr.as_ref(), &y_tr, None, fold_rng.seed_value())?;
            let x_val = subset_mat(x, val_rows);
            let probs = fitted.predict_proba(x_val.as_ref())?;
            Ok(val_rows
                .iter()
                .copied()
                .zip(probs.into_iter().map(|p| p.clamp(clip, 1.0 - clip)))
                .collect())
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    for res in fold_results {
        for (idx, val) in res? {
            out[idx] = val;
        }
    }
    Ok(out)
}

/// Cross-fit a binary [`ClassifierFactory`] on all training rows per fold.
pub(crate) fn cross_fit_classifier(
    x: MatRef<'_, f64>,
    y: &[f64],
    folds: &[Vec<usize>],
    learner: &dyn ClassifierFactory,
    clip: f64,
    seed: u64,
) -> SoResult<Vec<f64>> {
    cross_fit_subset_classifier(x, y, None, folds, learner, clip, seed)
}

/// Strictly cross-fit a binary [`ClassifierFactory`] returning raw unclipped out-of-fold
/// probabilities and rejecting any training fold with fewer than 2 treated or 2 control units
/// (zero silent constant-probability fallback or silent clipping).
pub(crate) fn cross_fit_classifier_strict(
    x: MatRef<'_, f64>,
    y: &[f64],
    folds: &[Vec<usize>],
    learner: &dyn ClassifierFactory,
    seed: u64,
) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let fold_seeds = SoRng::seed(seed).split_streams(folds.len());

    let fold_results: Vec<FoldPredResult> = folds
        .iter()
        .zip(fold_seeds.iter())
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(val_rows, fold_rng)| {
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
            let y_tr = subset_slice(y, &train_rows);
            let n_pos = y_tr.iter().filter(|&&v| v >= 0.5).count();
            let n_neg = y_tr.len().saturating_sub(n_pos);
            if n_pos < 2 || n_neg < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "cross-fitting classifier training fold (requires >= 2 treated and >= 2 control units)"
                        .to_owned(),
                    required: 2,
                    actual: n_pos.min(n_neg),
                });
            }
            let x_tr = subset_mat(x, &train_rows);
            let fitted = learner.fit(x_tr.as_ref(), &y_tr, None, fold_rng.seed_value())?;
            let x_val = subset_mat(x, val_rows);
            let probs = fitted.predict_proba(x_val.as_ref())?;
            if probs.len() != val_rows.len() {
                return Err(SoError::DimensionMismatch {
                    context: "cross-fitting classifier predict_proba".to_owned(),
                    expected: val_rows.len(),
                    actual: probs.len(),
                });
            }
            Ok(val_rows.iter().copied().zip(probs).collect())
        })
        .collect();

    let mut out = vec![0.0_f64; n];
    for res in fold_results {
        for (idx, val) in res? {
            out[idx] = val;
        }
    }
    Ok(out)
}

/// Internal OLS + robust/clustered sandwich inference result.
pub(crate) struct OlsVcovOutput {
    pub(crate) coef: Vec<f64>,
    pub(crate) vcov: Mat<f64>,
    pub(crate) std_errors: Vec<f64>,
    pub(crate) t_stats: Vec<f64>,
    pub(crate) p_values: Vec<f64>,
    pub(crate) conf_int: Vec<ConfInt>,
}

/// Solve least squares $\min_\theta \|X \theta - y\|_2$ via rank-revealing QR and compute
/// exact heteroskedasticity- or cluster-robust covariance via `so_reg::compute_sandwich_vcov`.
pub(crate) fn ols_with_vcov(
    x: MatRef<'_, f64>,
    y: &[f64],
    vcov_kind: VcovKind,
    clusters: Option<&[usize]>,
    alpha: f64,
) -> SoResult<OlsVcovOutput> {
    let (n, p) = validate_x_and_y("ols_with_vcov", x, y)?;
    validate_alpha("ols_with_vcov", alpha)?;

    let qr = ColPivQrSolver::factor(x, None)?;
    let rank = qr.rank();
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "design matrix has numerical rank 0".to_owned(),
        ));
    }
    if n <= rank {
        return Err(SoError::InsufficientObservations {
            context: "ols_with_vcov residual degrees of freedom".to_owned(),
            required: rank + 1,
            actual: n,
        });
    }

    let beta_col = qr.solve_ls(col_ref_from_slice(y))?;
    let coef = col_to_vec(beta_col.as_ref());
    let fitted = mat_vec_mul(x, &coef)?;
    let resid: Vec<f64> = y
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();
    let rss: f64 = resid.iter().map(|&r| r * r).sum();
    let df_resid = (n - rank) as f64;
    let sigma2 = rss / df_resid;

    let bread = qr.xtx_pinv()?;
    let hat_diag = qr.hat_diag()?;
    let scores = Mat::from_fn(n, p, |i, j| x[(i, j)] * resid[i]);

    let eff_kind = if let Some(cl) = clusters {
        let mut uniq = cl.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        VcovKind::Clustered {
            groups: uniq.len(),
            small_sample_correction: true,
        }
    } else {
        vcov_kind
    };

    let mut req = VcovRequest::new(eff_kind, df_resid)
        .with_hat_diag(&hat_diag)
        .with_sigma2(sigma2);
    if let Some(cl) = clusters {
        req = req.with_cluster(ClusterSpec::OneWay(cl));
    }

    let vcov = compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req)?;
    let crit = normal_crit(alpha);
    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);

    for (j, &bj) in coef.iter().enumerate() {
        let se = vcov[(j, j)].max(0.0).sqrt();
        let stat = if se > 0.0 {
            bj / se
        } else if bj.abs() <= 1e-15 {
            0.0
        } else {
            f64::INFINITY * bj.signum()
        };
        let pval = normal_two_sided_p(stat);
        let half = crit * se;
        std_errors.push(se);
        t_stats.push(stat);
        p_values.push(pval);
        conf_int.push(ConfInt::new(bj - half, bj + half, 1.0 - alpha)?);
    }

    Ok(OlsVcovOutput {
        coef,
        vcov,
        std_errors,
        t_stats,
        p_values,
        conf_int,
    })
}
