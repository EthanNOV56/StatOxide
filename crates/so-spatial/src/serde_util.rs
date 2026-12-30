//! Internal serialization, inference, BH-FDR, and design-matrix helpers shared across `so-spatial`.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{Alternative, CoefficientRow, ConfInt, SoError, SoResult, SummaryTable};
use so_dist::{ChiSquared, ContinuousDist, StudentT};
use so_linalg::{Mat, MatRef, mat_from_row_major, mat_to_row_major};
use so_special::{norm_cdf, norm_ppf, norm_sf};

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

/// Validate a two-sided significance level `alpha` strictly inside `(0, 1)`.
pub(crate) fn validate_alpha(alpha: f64) -> SoResult<()> {
    if !alpha.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "alpha".to_owned(),
            index: 0,
        });
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "alpha must lie strictly in (0, 1), got {alpha}"
        )));
    }
    Ok(())
}

/// Compute two-sided critical value (`StudentT` when `df > 0`, standard normal otherwise).
pub(crate) fn crit_value(alpha: f64, df: Option<f64>) -> SoResult<f64> {
    validate_alpha(alpha)?;
    let prob = 1.0 - 0.5 * alpha;
    match df {
        Some(nu) if nu.is_finite() && nu > 0.0 => {
            let t = StudentT::new(nu)?;
            let c = t.ppf(prob);
            if !c.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite Student-t critical value for df={nu}, alpha={alpha}"
                )));
            }
            Ok(c)
        }
        _ => {
            let c = norm_ppf(prob);
            if !c.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite normal critical value for alpha={alpha}"
                )));
            }
            Ok(c)
        }
    }
}

/// Compute two-sided p-value for test statistic `stat` under Student-t (when `df > 0`) or Normal.
pub(crate) fn two_sided_p_value(stat: f64, df: Option<f64>) -> SoResult<f64> {
    if !stat.is_finite() {
        return Ok(f64::NAN);
    }
    let abs_stat = stat.abs();
    let p = match df {
        Some(nu) if nu.is_finite() && nu > 0.0 => 2.0 * StudentT::new(nu)?.sf(abs_stat),
        _ => 2.0 * norm_sf(abs_stat),
    };
    Ok(p.clamp(0.0, 1.0))
}

/// Compute normal p-value under a chosen [`Alternative`].
pub(crate) fn normal_p_value(z: f64, alternative: Alternative) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    let p = match alternative {
        Alternative::TwoSided => 2.0 * norm_sf(z.abs()),
        Alternative::Greater => norm_sf(z),
        Alternative::Less => norm_cdf(z),
    };
    p.clamp(0.0, 1.0)
}

/// Upper-tail survival function of $\chi^2_{\mathrm{df}}$ at `stat`.
pub(crate) fn chi2_sf(stat: f64, df: f64) -> SoResult<f64> {
    if !stat.is_finite() {
        return Err(SoError::NumericalInstability(
            "non-finite chi-squared statistic".to_owned(),
        ));
    }
    let dist = ChiSquared::new(df)?;
    Ok(dist.sf(stat.max(0.0)).clamp(0.0, 1.0))
}

/// Self-contained Benjamini–Hochberg step-up FDR $q$-values.
pub(crate) fn bh_fdr(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        let pa = if p_values[a].is_finite() {
            p_values[a]
        } else {
            1.0
        };
        let pb = if p_values[b].is_finite() {
            p_values[b]
        } else {
            1.0
        };
        pa.total_cmp(&pb).then_with(|| a.cmp(&b))
    });

    let mut q_sorted = vec![1.0_f64; m];
    let m_f = m as f64;
    for (rank, &idx) in order.iter().enumerate() {
        let p = if p_values[idx].is_finite() {
            p_values[idx].clamp(0.0, 1.0)
        } else {
            1.0
        };
        q_sorted[rank] = (p * m_f / ((rank + 1) as f64)).min(1.0);
    }
    for rank in (0..m.saturating_sub(1)).rev() {
        if q_sorted[rank] > q_sorted[rank + 1] {
            q_sorted[rank] = q_sorted[rank + 1];
        }
    }

    let mut out = vec![1.0_f64; m];
    for (rank, &idx) in order.iter().enumerate() {
        out[idx] = if p_values[idx].is_finite() {
            q_sorted[rank]
        } else {
            f64::NAN
        };
    }
    out
}

/// Tuple of `(std_errors, test_stats, p_values, conf_int)` derived from a covariance matrix.
pub(crate) type InferenceTuple = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<ConfInt>);

/// Build `(std_errors, test_stats, p_values, conf_int)` from point estimates and covariance diagonal.
pub(crate) fn inference_from_vcov(
    estimates: &[f64],
    vcov: &Mat<f64>,
    df: Option<f64>,
    alpha: f64,
) -> SoResult<InferenceTuple> {
    let k = estimates.len();
    let crit = crit_value(alpha, df)?;
    let level = 1.0 - alpha;

    let mut std_errors = Vec::with_capacity(k);
    let mut stats = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    let mut conf_int = Vec::with_capacity(k);

    for (j, &est) in estimates.iter().enumerate() {
        let var_j = vcov[(j, j)].max(0.0);
        let se = var_j.sqrt();
        let stat = if se > 0.0 {
            est / se
        } else if est == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(est)
        };
        let p_val = if stat.is_finite() {
            two_sided_p_value(stat, df)?
        } else {
            0.0
        };
        let half = crit * se;
        let ci = ConfInt::new(est - half, est + half, level)?;
        std_errors.push(se);
        stats.push(stat);
        p_values.push(p_val);
        conf_int.push(ci);
    }

    Ok((std_errors, stats, p_values, conf_int))
}

/// Resolve default column names when caller omits explicit names.
pub(crate) fn resolve_names(
    names: Option<Vec<String>>,
    k: usize,
    prefix: &str,
) -> SoResult<Vec<String>> {
    match names {
        Some(v) => {
            if v.len() != k {
                return Err(SoError::DimensionMismatch {
                    context: format!("{prefix} names"),
                    expected: k,
                    actual: v.len(),
                });
            }
            Ok(v)
        }
        None => Ok((0..k).map(|j| format!("{prefix}{j}")).collect()),
    }
}

/// Identify constant columns (such as an intercept column) in `x` so spatial lags
/// $W X_{\text{slx}}$ never introduce collinearity with the intercept.
pub(crate) fn detect_constant_columns(x: MatRef<'_, f64>) -> Vec<bool> {
    let n = x.nrows();
    let p = x.ncols();
    let mut is_const = vec![false; p];
    if n == 0 {
        return is_const;
    }
    for (j, flag) in is_const.iter_mut().enumerate() {
        let first = x[(0, j)];
        let mut max_abs = first.abs();
        let mut max_diff = 0.0_f64;
        for i in 1..n {
            let v = x[(i, j)];
            max_abs = max_abs.max(v.abs());
            max_diff = max_diff.max((v - first).abs());
        }
        let tol = 1e-12 * max_abs.max(1.0);
        *flag = max_diff <= tol;
    }
    is_const
}

/// Compute unadjusted $R^2 = 1 - \mathrm{RSS}/\mathrm{TSS}$ (returns `0.0` if $\mathrm{TSS} == 0$).
pub(crate) fn compute_r_squared(y: &[f64], residuals: &[f64]) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let n_f = y.len() as f64;
    let y_mean = y.iter().sum::<f64>() / n_f;
    let tss: f64 = y.iter().map(|&yi| (yi - y_mean) * (yi - y_mean)).sum();
    let rss: f64 = residuals.iter().map(|&r| r * r).sum();
    if tss <= 0.0 { 0.0 } else { 1.0 - rss / tss }
}

/// Borrowed coefficient columns passed to [`build_summary`].
pub(crate) struct SummaryInput<'a> {
    pub(crate) names: &'a [String],
    pub(crate) estimates: &'a [f64],
    pub(crate) std_errors: &'a [f64],
    pub(crate) statistics: &'a [f64],
    pub(crate) p_values: &'a [f64],
    pub(crate) conf_int: &'a [ConfInt],
}

/// Construct a [`SummaryTable`] from standard coefficient vectors.
pub(crate) fn build_summary(
    title: &str,
    metadata: Vec<(String, String)>,
    input: &SummaryInput<'_>,
    notes: Vec<String>,
) -> SummaryTable {
    let mut table = SummaryTable::new(title);
    table.metadata = metadata;
    table.rows = (0..input.names.len())
        .map(|j| CoefficientRow {
            name: input.names[j].clone(),
            estimate: input.estimates[j],
            std_error: input.std_errors[j],
            statistic: input.statistics[j],
            p_value: input.p_values[j],
            conf_int: input.conf_int[j],
        })
        .collect();
    table.notes = notes;
    table
}
