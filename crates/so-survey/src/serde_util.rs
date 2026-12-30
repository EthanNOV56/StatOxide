//! Internal serialization, inference, and numerical helpers shared across `so-survey`.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{CoefficientRow, ConfInt, SoError, SoResult, SummaryTable};
use so_dist::{ContinuousDist, StudentT};
use so_linalg::{Mat, mat_from_row_major, mat_to_row_major};
use so_special::{norm_ppf, norm_sf};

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

/// Compute two-sided critical value (`StudentT` when `df > 0`, standard normal fallback otherwise).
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

/// Compute two-sided p-value for test statistic `stat` under Student-$t$ (when `df > 0`) or Normal.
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
