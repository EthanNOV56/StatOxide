//! Inter-rater reliability and categorical agreement coefficients:
//! Cohen's $\kappa$ (unweighted, Cicchetti–Allison linear-weighted, Fleiss–Cohen
//! quadratic-weighted with exact Fleiss–Cohen–Everitt asymptotic standard errors)
//! and Fleiss' multi-rater $\kappa$ (with Fleiss–Nee–Landis null standard error).
//!
//! Matches `statsmodels.stats.inter_rater.{cohens_kappa, fleiss_kappa}`.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult};
use so_linalg::{MatRef, dot, validate_finite_mat};
use so_special::{NeumaierSum, norm_ppf, norm_sf};

/// Agreement weighting scheme for [`cohens_kappa`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KappaWeights {
    /// Exact categorical agreement ($w_{ij} = \mathbf{1}_{i = j}$).
    #[default]
    Unweighted,
    /// Cicchetti–Allison linear agreement weights $w_{ij} = 1 - |i - j| / (k - 1)$.
    Linear,
    /// Fleiss–Cohen quadratic agreement weights $w_{ij} = 1 - (i - j)^2 / (k - 1)^2$.
    Quadratic,
}

/// Complete inter-rater agreement result returned by [`cohens_kappa`] and [`fleiss_kappa`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KappaResult {
    /// Estimated agreement coefficient $\hat{\kappa} \le 1$.
    pub kappa: f64,
    /// Asymptotic standard error of $\hat{\kappa}$.
    pub std_error: f64,
    /// Asymptotic standard error under the null hypothesis $H_0: \kappa = 0$.
    pub std_error_null: f64,
    /// Two-sided $z$-statistic $\hat{\kappa} / \mathrm{SE}_0$ testing $H_0: \kappa = 0$.
    pub z_stat: f64,
    /// Two-sided $p$-value for $H_0: \kappa = 0$.
    pub p_value: f64,
    /// Observed (weighted) agreement proportion $p_o$.
    pub observed_agreement: f64,
    /// Expected chance (weighted) agreement proportion $p_e$.
    pub expected_agreement: f64,
    /// Maximum attainable unweighted $\kappa$ given fixed marginals (populated for Cohen's $\kappa$).
    pub kappa_max: Option<f64>,
    /// 95% asymptotic confidence interval for $\kappa$, when standard error is finite.
    pub conf_int: Option<ConfInt>,
}

/// Cohen's $\kappa$ (unweighted, linear-weighted, or quadratic-weighted) for two raters
/// scoring subjects into $k \ge 2$ categories, with Fleiss–Cohen–Everitt (1969)
/// asymptotic standard errors (matching `statsmodels.stats.inter_rater.cohens_kappa`).
///
/// `table` is a square $k \times k$ contingency matrix of non-negative rating counts.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `table` is not square,
/// [`SoError::InsufficientObservations`] if $k < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if any entry is negative, the grand
/// total is zero, or expected chance agreement equals `1.0`.
pub fn cohens_kappa(table: MatRef<'_, f64>, weights: KappaWeights) -> SoResult<KappaResult> {
    let k = table.nrows();
    if table.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "cohens_kappa contingency table must be square".to_owned(),
            expected: k,
            actual: table.ncols(),
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cohens_kappa categories".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("table", table)?;

    let mut total_acc = NeumaierSum::new();
    for i in 0..k {
        for j in 0..k {
            let v = table[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "cohens_kappa: negative count {v} at ({i}, {j})"
                )));
            }
            total_acc.add(v);
        }
    }
    let nobs = total_acc.sum();
    if nobs <= 0.0 || !nobs.is_finite() {
        return Err(SoError::InvalidInput(
            "cohens_kappa: contingency table total must be strictly positive".to_owned(),
        ));
    }

    let mut row_p = vec![0.0_f64; k];
    let mut col_p = vec![0.0_f64; k];
    for i in 0..k {
        let mut rs = NeumaierSum::new();
        for j in 0..k {
            let pij = table[(i, j)] / nobs;
            rs.add(pij);
            col_p[j] += pij;
        }
        row_p[i] = rs.sum();
    }

    let km1 = (k - 1) as f64;
    let weight_ij = |i: usize, j: usize| -> f64 {
        match weights {
            KappaWeights::Unweighted => {
                if i == j {
                    1.0
                } else {
                    0.0
                }
            }
            KappaWeights::Linear => 1.0 - (i.abs_diff(j) as f64) / km1,
            KappaWeights::Quadratic => {
                let d = (i.abs_diff(j) as f64) / km1;
                1.0 - d * d
            }
        }
    };

    let mut p_obs_acc = NeumaierSum::new();
    let mut p_exp_acc = NeumaierSum::new();
    for i in 0..k {
        for j in 0..k {
            let w = weight_ij(i, j);
            p_obs_acc.add(w * (table[(i, j)] / nobs));
            p_exp_acc.add(w * row_p[i] * col_p[j]);
        }
    }
    let p_obs = p_obs_acc.sum();
    let p_exp = p_exp_acc.sum();
    let denom = 1.0 - p_exp;
    if denom <= 0.0 {
        return Err(SoError::InvalidInput(
            "cohens_kappa: expected chance agreement is 1.0; kappa is undefined".to_owned(),
        ));
    }
    let kappa = (p_obs - p_exp) / denom;

    // Weighted marginal expectations: w_row[i] = sum_j w_{ij} c_j, w_col[j] = sum_i w_{ij} r_i.
    let mut w_row = vec![0.0_f64; k];
    let mut w_col = vec![0.0_f64; k];
    for i in 0..k {
        let mut s_r = NeumaierSum::new();
        let mut s_c = NeumaierSum::new();
        for j in 0..k {
            s_r.add(weight_ij(i, j) * col_p[j]);
            s_c.add(weight_ij(j, i) * row_p[j]);
        }
        w_row[i] = s_r.sum();
        w_col[i] = s_c.sum();
    }

    // Fleiss-Cohen-Everitt (1969) exact general variance and null variance.
    let one_minus_k = 1.0 - kappa;
    let mut sum_var = NeumaierSum::new();
    let mut sum_var0 = NeumaierSum::new();
    for i in 0..k {
        for j in 0..k {
            let w = weight_ij(i, j);
            let pij = table[(i, j)] / nobs;
            let eij = row_p[i] * col_p[j];
            let d_var = w - (w_row[i] + w_col[j]) * one_minus_k;
            sum_var.add(pij * d_var * d_var);
            let d_var0 = w - (w_row[i] + w_col[j]);
            sum_var0.add(eij * d_var0 * d_var0);
        }
    }

    let fac = 1.0 / (denom * denom * nobs);
    let term_c = kappa - p_exp * one_minus_k;
    let var_kappa = ((sum_var.sum() - term_c * term_c) * fac).max(0.0);
    let var_kappa0 = ((sum_var0.sum() - p_exp * p_exp) * fac).max(0.0);

    let std_error = var_kappa.sqrt();
    let std_error_null = var_kappa0.sqrt();
    let z_stat = if std_error_null > 0.0 {
        kappa / std_error_null
    } else {
        0.0
    };
    let p_value = (2.0 * norm_sf(z_stat.abs())).clamp(0.0, 1.0);

    let agree_exp_unw = dot(&row_p, &col_p)?;
    let min_marg_sum: f64 = row_p
        .iter()
        .zip(col_p.iter())
        .map(|(&rp, &cp)| rp.min(cp))
        .sum();
    let kappa_max = if 1.0 - agree_exp_unw > 0.0 {
        Some((min_marg_sum - agree_exp_unw) / (1.0 - agree_exp_unw))
    } else {
        None
    };

    let conf_int = if std_error.is_finite() {
        let half = norm_ppf(0.975) * std_error;
        Some(ConfInt::new(kappa - half, kappa + half, 0.95)?)
    } else {
        None
    };

    Ok(KappaResult {
        kappa,
        std_error,
        std_error_null,
        z_stat,
        p_value,
        observed_agreement: p_obs,
        expected_agreement: p_exp,
        kappa_max,
        conf_int,
    })
}

/// Fleiss' (1971) multi-rater $\kappa$ with Fleiss–Nee–Landis (1979) asymptotic standard error
/// (matching `statsmodels.stats.inter_rater.fleiss_kappa`).
///
/// `ratings` has shape `(n_subjects, n_categories)` where entry `(i, j)` counts how many
/// raters assigned subject `i` to category `j`. Every subject must be rated by the same
/// constant number of raters $n \ge 2$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `n_subjects < 2` or `n_categories < 2`,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if any
/// count is negative, row sums differ or are $< 2$, or expected chance agreement is `1.0`.
pub fn fleiss_kappa(ratings: MatRef<'_, f64>) -> SoResult<KappaResult> {
    let n_sub = ratings.nrows();
    let n_cat = ratings.ncols();
    if n_sub < 2 {
        return Err(SoError::InsufficientObservations {
            context: "fleiss_kappa subjects".to_owned(),
            required: 2,
            actual: n_sub,
        });
    }
    if n_cat < 2 {
        return Err(SoError::InsufficientObservations {
            context: "fleiss_kappa categories".to_owned(),
            required: 2,
            actual: n_cat,
        });
    }
    validate_finite_mat("ratings", ratings)?;

    let mut n_raters = 0.0_f64;
    let mut col_sums = vec![0.0_f64; n_cat];
    let mut p_i_acc = NeumaierSum::new();

    for i in 0..n_sub {
        let mut row_sum = 0.0_f64;
        let mut row_sq = 0.0_f64;
        for (j, col_sum) in col_sums.iter_mut().enumerate() {
            let v = ratings[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "fleiss_kappa: negative rating count {v} at ({i}, {j})"
                )));
            }
            row_sum += v;
            row_sq += v * v;
            *col_sum += v;
        }
        if i == 0 {
            if row_sum < 2.0 {
                return Err(SoError::InvalidInput(format!(
                    "fleiss_kappa requires at least 2 raters per subject, got {row_sum}"
                )));
            }
            n_raters = row_sum;
        } else if (row_sum - n_raters).abs() > 1e-9 * n_raters.max(1.0) {
            return Err(SoError::InvalidInput(format!(
                "fleiss_kappa requires equal rater count per subject (expected {n_raters}, row {i} has {row_sum})"
            )));
        }
        p_i_acc.add((row_sq - n_raters) / (n_raters * (n_raters - 1.0)));
    }

    let nf_sub = n_sub as f64;
    let total = nf_sub * n_raters;
    let p_obs = p_i_acc.sum() / nf_sub;

    let mut p_exp_acc = NeumaierSum::new();
    let mut p_cube_acc = NeumaierSum::new();
    for &cs in &col_sums {
        let pj = cs / total;
        p_exp_acc.add(pj * pj);
        p_cube_acc.add(pj * pj * pj);
    }
    let p_exp = p_exp_acc.sum();
    let p_cube = p_cube_acc.sum();
    let denom = 1.0 - p_exp;
    if denom <= 0.0 {
        return Err(SoError::InvalidInput(
            "fleiss_kappa: expected chance agreement is 1.0; kappa is undefined".to_owned(),
        ));
    }

    let kappa = (p_obs - p_exp) / denom;

    // Fleiss, Nee & Landis (1979) exact null variance under H0: kappa = 0.
    let numer = p_exp - (2.0 * n_raters - 3.0) * p_exp * p_exp + 2.0 * (n_raters - 2.0) * p_cube;
    let var0 = (2.0 * numer / (nf_sub * n_raters * (n_raters - 1.0) * denom * denom)).max(0.0);
    let std_error_null = var0.sqrt();
    let std_error = std_error_null;

    let z_stat = if std_error_null > 0.0 {
        kappa / std_error_null
    } else {
        0.0
    };
    let p_value = (2.0 * norm_sf(z_stat.abs())).clamp(0.0, 1.0);
    let conf_int = if std_error.is_finite() {
        let half = norm_ppf(0.975) * std_error;
        Some(ConfInt::new(kappa - half, kappa + half, 0.95)?)
    } else {
        None
    };

    Ok(KappaResult {
        kappa,
        std_error,
        std_error_null,
        z_stat,
        p_value,
        observed_agreement: p_obs,
        expected_agreement: p_exp,
        kappa_max: None,
        conf_int,
    })
}
