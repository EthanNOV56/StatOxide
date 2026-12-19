//! Multivariate hypothesis testing, discriminant analysis, Gaussian mixture models,
//! and high-dimensional covariance & sparse precision estimation.
//!
//! Includes:
//! - [`hotelling_t2_1samp`] & [`hotelling_t2_2samp`]: exact Hotelling's $T^2$ tests with $F$-distribution p-values
//! - [`manova`]: one-way MANOVA via exact eigenvalues of $E^{-1} H$ returning Pillai's Trace,
//!   Wilks' $\Lambda$, Hotelling–Lawley Trace, and Roy's Largest Root with $F$-tests
//! - [`box_m_test`]: Box's $M$ test for homogeneity of covariance matrices
//! - [`mardia_normality_test`] & [`henze_zirkler_test`]: multivariate normality tests
//! - [`LdaModel`] & [`QdaModel`]: regularized linear & quadratic discriminant analysis
//! - [`GaussianMixture`]: $k$-means++ seeded multi-start EM with log-space responsibilities,
//!   four covariance structures (`Full`, `Tied`, `Diag`, `Spherical`), AIC, BIC, and ICL
//! - [`ledoit_wolf_cov`], [`oas_cov`], and [`graphical_lasso`]: analytical shrinkage covariances
//!   and Friedman–Hastie–Tibshirani sparse inverse covariance estimation

use std::collections::BTreeMap;
use std::f64::consts::SQRT_2;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative, validate_positive,
    validate_probability,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, gram_xtx, validate_finite_mat,
};
use so_special::{NeumaierSum, logsumexp, norm_sf};
use so_stats::cov_matrix;

use crate::utils::{
    HALF_LN_2PI, aic_bic, cholesky_with_jitter, column_means_and_stds, serde_mat, serde_vec_mat,
    symmetrize, validate_data_mat, validate_square_symmetric,
};

// ============================================================================
// 1. Hotelling's T^2 Tests
// ============================================================================

/// Result of a one-sample or two-sample Hotelling's $T^2$ test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotellingResult {
    /// Hotelling's $T^2$ statistic.
    pub t2_stat: f64,
    /// Exact equivalent $F$-statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom ($p$).
    pub df1: f64,
    /// Denominator degrees of freedom ($n - p$ or $n_1 + n_2 - p - 1$).
    pub df2: f64,
    /// Exact upper-tail $F$-distribution p-value.
    pub p_value: f64,
    /// Mean difference vector ($\bar{x} - \mu_0$ or $\bar{x}_1 - \bar{x}_2$).
    pub mean_diff: Vec<f64>,
}

/// One-sample Hotelling's $T^2$ test of $H_0: \mu = \mu_0$ on an $n \times p$ sample matrix.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::DimensionMismatch`]
/// if `mu0.len() != x.ncols()`, [`SoError::SingularMatrix`] if the sample covariance matrix
/// is singular, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn hotelling_t2_1samp(x: MatRef<'_, f64>, mu0: &[f64]) -> SoResult<HotellingResult> {
    validate_data_mat("hotelling_t2_1samp", x, 2, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    if mu0.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "hotelling_t2_1samp mu0".to_owned(),
            expected: p,
            actual: mu0.len(),
        });
    }
    validate_finite_slice("mu0", mu0)?;
    if n <= p {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_1samp (need n > p)".to_owned(),
            required: p + 1,
            actual: n,
        });
    }

    let (means, _) = column_means_and_stds(x, 1);
    let diff: Vec<f64> = means
        .iter()
        .zip(mu0.iter())
        .map(|(&m, &m0)| m - m0)
        .collect();
    let s = cov_matrix(x, 1)?;
    let chol = CholeskySolver::factor(s.as_ref())?;
    let sol = chol.solve(col_ref_from_slice(&diff))?;
    let quad: f64 = diff.iter().zip(sol.iter()).map(|(&d, &v)| d * v).sum();

    let nf = n as f64;
    let pf = p as f64;
    let t2_stat = (nf * quad).max(0.0);
    let df1 = pf;
    let df2 = (n - p) as f64;
    let f_stat = (df2 / (pf * (nf - 1.0))) * t2_stat;
    let p_value = FisherF::new(df1, df2)?.sf(f_stat);

    Ok(HotellingResult {
        t2_stat,
        f_stat,
        df1,
        df2,
        p_value,
        mean_diff: diff,
    })
}

/// Two-sample pooled-covariance Hotelling's $T^2$ test of $H_0: \mu_1 = \mu_2$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if column counts differ,
/// [`SoError::InsufficientObservations`] if $n_1 < 2$, $n_2 < 2$, or $n_1 + n_2 - 2 \le p$,
/// [`SoError::SingularMatrix`] if the pooled covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn hotelling_t2_2samp(x1: MatRef<'_, f64>, x2: MatRef<'_, f64>) -> SoResult<HotellingResult> {
    validate_data_mat("hotelling_t2_2samp x1", x1, 2, 1)?;
    validate_data_mat("hotelling_t2_2samp x2", x2, 2, 1)?;
    let n1 = x1.nrows();
    let n2 = x2.nrows();
    let p = x1.ncols();
    if x2.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "hotelling_t2_2samp columns".to_owned(),
            expected: p,
            actual: x2.ncols(),
        });
    }
    if n1 + n2 <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "hotelling_t2_2samp (need n1 + n2 > p + 1)".to_owned(),
            required: p + 2,
            actual: n1 + n2,
        });
    }

    let (m1, _) = column_means_and_stds(x1, 1);
    let (m2, _) = column_means_and_stds(x2, 1);
    let diff: Vec<f64> = m1.iter().zip(m2.iter()).map(|(&a, &b)| a - b).collect();
    let s1 = cov_matrix(x1, 1)?;
    let s2 = cov_matrix(x2, 1)?;

    let w1 = (n1 - 1) as f64;
    let w2 = (n2 - 1) as f64;
    let denom = (n1 + n2 - 2) as f64;
    let mut s_pool = Mat::from_fn(p, p, |i, j| (w1 * s1[(i, j)] + w2 * s2[(i, j)]) / denom);
    symmetrize(&mut s_pool);

    let chol = CholeskySolver::factor(s_pool.as_ref())?;
    let sol = chol.solve(col_ref_from_slice(&diff))?;
    let quad: f64 = diff.iter().zip(sol.iter()).map(|(&d, &v)| d * v).sum();

    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let pf = p as f64;
    let t2_stat = ((n1f * n2f) / (n1f + n2f) * quad).max(0.0);
    let df1 = pf;
    let df2 = (n1 + n2 - p - 1) as f64;
    let f_stat = (df2 / (pf * denom)) * t2_stat;
    let p_value = FisherF::new(df1, df2)?.sf(f_stat);

    Ok(HotellingResult {
        t2_stat,
        f_stat,
        df1,
        df2,
        p_value,
        mean_diff: diff,
    })
}

// ============================================================================
// 2. One-Way MANOVA
// ============================================================================

/// One of the four classical MANOVA multivariate test statistics and its $F$-test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManovaStat {
    /// Multivariate statistic value (Pillai $V$, Wilks $\Lambda$, Hotelling–Lawley $U$, or Roy $\theta$).
    pub value: f64,
    /// Exact or approximate $F$-statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom.
    pub df1: f64,
    /// Denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail $F$-distribution p-value.
    pub p_value: f64,
}

/// Complete one-way MANOVA result containing hypothesis/error SSCP matrices, eigenvalues of
/// $E^{-1} H$, and all four classical multivariate tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManovaResult {
    /// Total number of observations $N$.
    pub n_obs: usize,
    /// Number of response variables $p$.
    pub n_vars: usize,
    /// Number of distinct groups $g$.
    pub n_groups: usize,
    /// Hypothesis degrees of freedom $\nu_h = g - 1$.
    pub df_hypothesis: usize,
    /// Residual/error degrees of freedom $\nu_e = N - g$.
    pub df_error: usize,
    /// Non-negative eigenvalues of $E^{-1} H$ in descending order.
    pub eigenvalues: Vec<f64>,
    /// Between-groups hypothesis SSCP matrix $H \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub hypothesis_sscp: Mat<f64>,
    /// Within-groups error SSCP matrix $E \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub error_sscp: Mat<f64>,
    /// Pillai–Bartlett trace $V = \sum_{i=1}^s \frac{\lambda_i}{1 + \lambda_i}$.
    pub pillai: ManovaStat,
    /// Wilks' lambda $\Lambda = \prod_{i=1}^s \frac{1}{1 + \lambda_i}$.
    pub wilks: ManovaStat,
    /// Hotelling–Lawley trace $U = \sum_{i=1}^s \lambda_i$.
    pub hotelling_lawley: ManovaStat,
    /// Roy's largest root $\theta = \lambda_1$ (upper-bound $F$-test).
    pub roy: ManovaStat,
}

/// Perform one-way Multivariate Analysis of Variance (MANOVA) on $N \times p$ response matrix
/// `y_mat` grouped by integer labels `groups`.
///
/// Computes exact real non-negative eigenvalues of $E^{-1} H$ via Cholesky whitening
/// $L_E^{-1} H L_E^{-\top}$ and reports Pillai's Trace, Wilks' Lambda, Hotelling–Lawley Trace,
/// and Roy's Largest Root matching R `summary.manova`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `groups.len() != y_mat.nrows()`,
/// [`SoError::InvalidInput`] if fewer than 2 distinct groups exist,
/// [`SoError::InsufficientObservations`] if $\nu_e = N - g < p$,
/// [`SoError::SingularMatrix`] if $E$ is not SPD, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn manova(y_mat: MatRef<'_, f64>, groups: &[usize]) -> SoResult<ManovaResult> {
    validate_data_mat("manova", y_mat, 3, 1)?;
    let n = y_mat.nrows();
    let p = y_mat.ncols();
    if groups.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "manova groups length".to_owned(),
            expected: n,
            actual: groups.len(),
        });
    }

    let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (row, &g) in groups.iter().enumerate() {
        buckets.entry(g).or_default().push(row);
    }
    let n_groups = buckets.len();
    if n_groups < 2 {
        return Err(SoError::InvalidInput(format!(
            "manova requires at least 2 distinct groups, got {n_groups}"
        )));
    }
    let df_h = n_groups - 1;
    let df_e = n - n_groups;
    if df_e < p {
        return Err(SoError::InsufficientObservations {
            context: "manova error degrees of freedom (need N - g >= p)".to_owned(),
            required: n_groups + p,
            actual: n,
        });
    }

    let (overall_mean, _) = column_means_and_stds(y_mat, 1);
    let mut h_mat = Mat::<f64>::zeros(p, p);
    let mut e_mat = Mat::<f64>::zeros(p, p);

    for rows in buckets.values() {
        let nk = rows.len() as f64;
        let mut g_mean = vec![0.0_f64; p];
        for &r in rows {
            for (j, slot) in g_mean.iter_mut().enumerate() {
                *slot += y_mat[(r, j)] / nk;
            }
        }
        // Accumulate H += n_k (mean_k - mean)(mean_k - mean)^T
        for j in 0..p {
            let dj = g_mean[j] - overall_mean[j];
            for i in 0..p {
                h_mat[(i, j)] += nk * (g_mean[i] - overall_mean[i]) * dj;
            }
        }
        // Accumulate E += sum_{r in k} (y_r - mean_k)(y_r - mean_k)^T
        for &r in rows {
            for j in 0..p {
                let dj = y_mat[(r, j)] - g_mean[j];
                for i in 0..p {
                    e_mat[(i, j)] += (y_mat[(r, i)] - g_mean[i]) * dj;
                }
            }
        }
    }
    symmetrize(&mut h_mat);
    symmetrize(&mut e_mat);

    // Symmetric generalized eigenproblem: eigenvalues(E^{-1} H) == eigenvalues(L_E^{-1} H L_E^{-T})
    let chol_e = CholeskySolver::factor(e_mat.as_ref())?;
    let le_inv_h = chol_e.solve_lower_mat(h_mat.as_ref())?;
    let tmp_t = Mat::from_fn(p, p, |i, j| le_inv_h[(j, i)]);
    let mut sym_m = chol_e.solve_lower_mat(tmp_t.as_ref())?;
    symmetrize(&mut sym_m);

    let eig = SymEigSolver::factor(sym_m.as_ref())?;
    let mut eigenvalues: Vec<f64> = eig
        .eigenvalues()
        .iter()
        .rev()
        .map(|&v| v.max(0.0))
        .collect();
    let s_rank = p.min(df_h);
    eigenvalues.truncate(p);

    let pf = p as f64;
    let qf = df_h as f64;
    let ef = df_e as f64;
    let sf = s_rank as f64;
    let m_df = 0.5 * ((pf - qf).abs() - 1.0);
    let n_df = 0.5 * (ef - pf - 1.0);

    let eval_f_pval = |f_val: f64, df1: f64, df2: f64, test_name: &str| -> SoResult<f64> {
        if df1 <= 0.0 || df2 <= 0.0 || !df1.is_finite() || !df2.is_finite() {
            return Err(SoError::InsufficientObservations {
                context: format!(
                    "manova {test_name} F-approximation requires positive degrees of freedom (got df1 = {df1:.2}, df2 = {df2:.2})"
                ),
                required: n_groups + p + 1,
                actual: n,
            });
        }
        if f_val.is_finite() {
            Ok(FisherF::new(df1, df2)?.sf(f_val.max(0.0)))
        } else if f_val.is_infinite() && f_val > 0.0 {
            Ok(0.0)
        } else {
            Err(SoError::NumericalInstability(format!(
                "manova {test_name} produced non-finite F-statistic"
            )))
        }
    };

    // 1. Pillai's Trace
    let pillai_val: f64 = eigenvalues[..s_rank].iter().map(|&l| l / (1.0 + l)).sum();
    let pillai_df1 = sf * (2.0 * m_df + sf + 1.0);
    let pillai_df2 = sf * (2.0 * n_df + sf + 1.0);
    let pillai_f = if (sf - pillai_val) > 1e-15 {
        ((2.0 * n_df + sf + 1.0) / (2.0 * m_df + sf + 1.0)) * (pillai_val / (sf - pillai_val))
    } else {
        f64::INFINITY
    };
    let pillai_p = eval_f_pval(pillai_f, pillai_df1, pillai_df2, "Pillai")?;

    // 2. Wilks' Lambda (Rao's F approximation)
    let wilks_val: f64 = eigenvalues[..s_rank]
        .iter()
        .map(|&l| 1.0 / (1.0 + l))
        .product();
    let wilks_df1 = pf * qf;
    let t_den = pf * pf + qf * qf - 5.0;
    let t_rao = if t_den > 0.0 {
        ((pf * pf * qf * qf - 4.0) / t_den).sqrt()
    } else {
        1.0
    };
    let wilks_df2 = (ef - 0.5 * (pf - qf + 1.0)) * t_rao - 0.5 * (pf * qf - 2.0);
    let wilks_f = if wilks_val > 1e-300 {
        let lam_root = wilks_val.powf(1.0 / t_rao);
        ((1.0 - lam_root) / lam_root) * (wilks_df2 / wilks_df1)
    } else {
        f64::INFINITY
    };
    let wilks_p = eval_f_pval(wilks_f, wilks_df1, wilks_df2, "Wilks")?;

    // 3. Hotelling-Lawley Trace (R stats:::HL)
    let hl_val: f64 = eigenvalues[..s_rank].iter().sum();
    let hl_df1 = sf * (2.0 * m_df + sf + 1.0);
    let hl_df2 = 2.0 * (sf * n_df + 1.0);
    let hl_f = if hl_df2 > 0.0 {
        (hl_df2 * hl_val) / (sf * hl_df1)
    } else {
        return Err(SoError::InsufficientObservations {
            context: format!(
                "manova Hotelling-Lawley F-approximation requires positive denominator df (got df2 = {hl_df2:.2}; need N - g >= p + 1 when min(p, g - 1) >= 2)"
            ),
            required: n_groups + p + 1,
            actual: n,
        });
    };
    let hl_p = eval_f_pval(hl_f, hl_df1, hl_df2, "Hotelling-Lawley")?;

    // 4. Roy's Largest Root (upper-bound F-test matching R summary.manova)
    let roy_val = eigenvalues.first().copied().unwrap_or(0.0);
    let r_max = pf.max(qf);
    let roy_df1 = r_max;
    let roy_df2 = ef - r_max + qf;
    let roy_f = if roy_df2 > 0.0 {
        roy_val * (roy_df2 / roy_df1)
    } else {
        return Err(SoError::InsufficientObservations {
            context: format!(
                "manova Roy F-approximation requires positive denominator df (got df2 = {roy_df2:.2})"
            ),
            required: n_groups + p + 1,
            actual: n,
        });
    };
    let roy_p = eval_f_pval(roy_f, roy_df1, roy_df2, "Roy")?;

    Ok(ManovaResult {
        n_obs: n,
        n_vars: p,
        n_groups,
        df_hypothesis: df_h,
        df_error: df_e,
        eigenvalues,
        hypothesis_sscp: h_mat,
        error_sscp: e_mat,
        pillai: ManovaStat {
            value: pillai_val,
            f_stat: pillai_f,
            df1: pillai_df1,
            df2: pillai_df2,
            p_value: pillai_p,
        },
        wilks: ManovaStat {
            value: wilks_val,
            f_stat: wilks_f,
            df1: wilks_df1,
            df2: wilks_df2,
            p_value: wilks_p,
        },
        hotelling_lawley: ManovaStat {
            value: hl_val,
            f_stat: hl_f,
            df1: hl_df1,
            df2: hl_df2,
            p_value: hl_p,
        },
        roy: ManovaStat {
            value: roy_val,
            f_stat: roy_f,
            df1: roy_df1,
            df2: roy_df2,
            p_value: roy_p,
        },
    })
}

// ============================================================================
// 3. Box's M Test, Mardia's Test & Henze–Zirkler MVN Test
// ============================================================================

/// Result of Box's $M$ test for homogeneity of covariance matrices across $g$ groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxMResult {
    /// Box's $M$ log-determinant ratio statistic.
    pub m_stat: f64,
    /// Box's $\chi^2$-corrected statistic $M (1 - c_1)$.
    pub chi2_stat: f64,
    /// $\chi^2$ degrees of freedom $\frac{p(p+1)(g-1)}{2}$.
    pub df: f64,
    /// Upper-tail $\chi^2$ p-value.
    pub p_value: f64,
    /// Box's $F$-approximation statistic.
    pub f_stat: f64,
    /// $F$-approximation numerator df.
    pub f_df1: f64,
    /// $F$-approximation denominator df.
    pub f_df2: f64,
    /// Upper-tail $F$-approximation p-value.
    pub f_p_value: f64,
}

/// Box's $M$ test of $H_0: \Sigma_1 = \dots = \Sigma_g$ across $g \ge 2$ group data matrices.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if fewer than 2 groups are provided,
/// [`SoError::DimensionMismatch`] if groups have differing column counts,
/// [`SoError::InsufficientObservations`] if any group has $n_k \le p$, or
/// [`SoError::SingularMatrix`] if any group covariance matrix is singular.
pub fn box_m_test(groups: &[MatRef<'_, f64>]) -> SoResult<BoxMResult> {
    if groups.len() < 2 {
        return Err(SoError::InvalidInput(format!(
            "box_m_test requires at least 2 groups, got {}",
            groups.len()
        )));
    }
    let p = groups[0].ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "box_m_test: matrices must have at least 1 column".to_owned(),
        ));
    }

    let g = groups.len();
    let mut s_pool = Mat::<f64>::zeros(p, p);
    let mut sum_log_det = 0.0_f64;
    let mut sum_inv_df = 0.0_f64;
    let mut sum_inv_df2 = 0.0_f64;
    let mut total_df = 0usize;

    for (idx, &mat) in groups.iter().enumerate() {
        validate_finite_mat("box_m_test group", mat)?;
        if mat.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: format!("box_m_test group {idx} columns"),
                expected: p,
                actual: mat.ncols(),
            });
        }
        let nk = mat.nrows();
        if nk <= p {
            return Err(SoError::InsufficientObservations {
                context: format!("box_m_test group {idx} (need n_k > p)"),
                required: p + 1,
                actual: nk,
            });
        }
        let s_k = cov_matrix(mat, 1)?;
        let chol_k = CholeskySolver::factor(s_k.as_ref())?;
        let df_k = (nk - 1) as f64;
        sum_log_det += df_k * chol_k.log_det();
        sum_inv_df += 1.0 / df_k;
        sum_inv_df2 += 1.0 / (df_k * df_k);
        total_df += nk - 1;
        for j in 0..p {
            for i in 0..p {
                s_pool[(i, j)] += df_k * s_k[(i, j)];
            }
        }
    }

    let nu = total_df as f64;
    for j in 0..p {
        for i in 0..p {
            s_pool[(i, j)] /= nu;
        }
    }
    symmetrize(&mut s_pool);
    let chol_pool = CholeskySolver::factor(s_pool.as_ref())?;
    let m_stat = (nu * chol_pool.log_det() - sum_log_det).max(0.0);

    let pf = p as f64;
    let gf = g as f64;
    let df = 0.5 * pf * (pf + 1.0) * (gf - 1.0);
    let c1 = ((2.0 * pf * pf + 3.0 * pf - 1.0) / (6.0 * (pf + 1.0) * (gf - 1.0)))
        * (sum_inv_df - 1.0 / nu);
    let c2 = (((pf - 1.0) * (pf + 2.0)) / (6.0 * (gf - 1.0))) * (sum_inv_df2 - 1.0 / (nu * nu));

    let chi2_stat = (m_stat * (1.0 - c1)).max(0.0);
    let p_value = ChiSquared::new(df)?.sf(chi2_stat);

    let (f_stat, f_df1, f_df2, f_p_value) = if (c2 - c1 * c1).abs() > 1e-15 {
        let f_df1 = df;
        if c2 > c1 * c1 {
            let f_df2 = (df + 2.0) / (c2 - c1 * c1);
            let b = df / (1.0 - c1 - df / f_df2);
            let f_val = (m_stat / b).max(0.0);
            let fp = FisherF::new(f_df1, f_df2)?.sf(f_val);
            (f_val, f_df1, f_df2, fp)
        } else {
            let f_df2 = (df + 2.0) / (c1 * c1 - c2);
            let b = f_df2 / (1.0 - c1 + 2.0 / f_df2);
            let f_val = if b > m_stat {
                ((f_df2 * m_stat) / (df * (b - m_stat))).max(0.0)
            } else {
                f64::INFINITY
            };
            let fp = if f_val.is_finite() {
                FisherF::new(f_df1, f_df2)?.sf(f_val)
            } else {
                0.0
            };
            (f_val, f_df1, f_df2, fp)
        }
    } else {
        (chi2_stat / df, df, f64::INFINITY, p_value)
    };

    Ok(BoxMResult {
        m_stat,
        chi2_stat,
        df,
        p_value,
        f_stat,
        f_df1,
        f_df2,
        f_p_value,
    })
}

/// Result of Mardia's (1970) multivariate skewness and kurtosis normality test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MardiaTestResult {
    /// Mardia's multivariate skewness $b_{1,p} = \frac{1}{n^2}\sum_{i,j} g_{ij}^3$.
    pub skewness: f64,
    /// $\chi^2$ test statistic for skewness (with small-sample correction when $n < 20$).
    pub skewness_chi2: f64,
    /// Degrees of freedom $\frac{p(p+1)(p+2)}{6}$.
    pub skewness_df: f64,
    /// Upper-tail $\chi^2$ p-value for multivariate skewness.
    pub skewness_p_value: f64,
    /// Mardia's multivariate kurtosis $b_{2,p} = \frac{1}{n}\sum_i g_{ii}^2$.
    pub kurtosis: f64,
    /// Standardized normal $z$-statistic for kurtosis against $\mathbb{E}[b_{2,p}] = p(p+2)$.
    pub kurtosis_z: f64,
    /// Two-sided normal p-value for multivariate kurtosis.
    pub kurtosis_p_value: f64,
}

/// Whiten rows $z_i = L^{-1}(x_i - \bar{x})$ where $S_{\text{ML}} = L L^\top = \frac{1}{n} X_c^\top X_c$.
fn whiten_rows_ml(context: &str, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let (means, _) = column_means_and_stds(x, 0);
    let s_ml = cov_matrix(x, 0)?;
    let chol = CholeskySolver::factor(s_ml.as_ref()).map_err(|_| {
        SoError::SingularMatrix(format!(
            "{context}: ML sample covariance matrix is singular"
        ))
    })?;
    // Centered transposed p x n so solve_lower_mat whitens all observations in one call
    let xc_t = Mat::from_fn(p, n, |j, i| x[(i, j)] - means[j]);
    let z_t = chol.solve_lower_mat(xc_t.as_ref())?;
    Ok(Mat::from_fn(n, p, |i, j| z_t[(j, i)]))
}

/// Mardia's (1970) multivariate skewness and kurtosis test for multivariate normality.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p + 1$,
/// [`SoError::SingularMatrix`] if the ML covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite entries.
pub fn mardia_normality_test(x: MatRef<'_, f64>) -> SoResult<MardiaTestResult> {
    validate_data_mat("mardia_normality_test", x, 3, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    if n <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "mardia_normality_test (need n > p + 1)".to_owned(),
            required: p + 2,
            actual: n,
        });
    }

    let z = whiten_rows_ml("mardia_normality_test", x)?;
    let mut skew_sum = 0.0_f64;
    let mut kurt_sum = 0.0_f64;

    for i in 0..n {
        let mut g_ii = 0.0_f64;
        for k in 0..p {
            let v = z[(i, k)];
            g_ii += v * v;
        }
        kurt_sum += g_ii * g_ii;
        skew_sum += g_ii * g_ii * g_ii;
        for j in (i + 1)..n {
            let mut g_ij = 0.0_f64;
            for k in 0..p {
                g_ij += z[(i, k)] * z[(j, k)];
            }
            skew_sum += 2.0 * g_ij * g_ij * g_ij;
        }
    }

    let nf = n as f64;
    let pf = p as f64;
    let skewness = (skew_sum / (nf * nf)).max(0.0);
    let kurtosis = kurt_sum / nf;

    let skewness_df = pf * (pf + 1.0) * (pf + 2.0) / 6.0;
    let skew_factor = if n < 20 {
        let c = ((pf + 1.0) * (nf + 1.0) * (nf + 3.0)) / (nf * ((nf + 1.0) * (pf + 1.0) - 6.0));
        (nf * c) / 6.0
    } else {
        nf / 6.0
    };
    let skewness_chi2 = (skew_factor * skewness).max(0.0);
    let skewness_p_value = ChiSquared::new(skewness_df)?.sf(skewness_chi2);

    let expected_kurt = pf * (pf + 2.0);
    let var_kurt = (8.0 * pf * (pf + 2.0)) / nf;
    let kurtosis_z = (kurtosis - expected_kurt) / var_kurt.sqrt();
    let kurtosis_p_value = (2.0 * norm_sf(kurtosis_z.abs())).clamp(0.0, 1.0);

    Ok(MardiaTestResult {
        skewness,
        skewness_chi2,
        skewness_df,
        skewness_p_value,
        kurtosis,
        kurtosis_z,
        kurtosis_p_value,
    })
}

/// Result of the Henze–Zirkler (1990) affine-invariant multivariate normality test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HenzeZirklerResult {
    /// Henze–Zirkler test statistic $T_\beta \ge 0$.
    pub statistic: f64,
    /// Optimal smoothing bandwidth $\beta$.
    pub beta: f64,
    /// Log-normal null approximation p-value.
    pub p_value: f64,
    /// Null log-normal location parameter $\mu_{\ln}$.
    pub lognorm_mu: f64,
    /// Null log-normal scale parameter $\sigma_{\ln}$.
    pub lognorm_sigma: f64,
}

/// Henze–Zirkler (1990) affine-invariant characteristic-function test of multivariate normality.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n \le p + 1$,
/// [`SoError::SingularMatrix`] if the ML covariance matrix is singular, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn henze_zirkler_test(x: MatRef<'_, f64>) -> SoResult<HenzeZirklerResult> {
    validate_data_mat("henze_zirkler_test", x, 3, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    if n <= p + 1 {
        return Err(SoError::InsufficientObservations {
            context: "henze_zirkler_test (need n > p + 1)".to_owned(),
            required: p + 2,
            actual: n,
        });
    }

    let z = whiten_rows_ml("henze_zirkler_test", x)?;
    let nf = n as f64;
    let pf = p as f64;
    let beta = (1.0 / SQRT_2) * ((nf * (2.0 * pf + 1.0)) / 4.0).powf(1.0 / (pf + 4.0));
    let b2 = beta * beta;
    let half_b2 = 0.5 * b2;
    let half_b2_over_1pb2 = 0.5 * b2 / (1.0 + b2);

    let mut term1_sum = nf; // diagonal j == k contributes exp(0) = 1
    let mut term2_sum = 0.0_f64;

    for i in 0..n {
        let mut norm_sq = 0.0_f64;
        for d in 0..p {
            let v = z[(i, d)];
            norm_sq += v * v;
        }
        term2_sum += (-half_b2_over_1pb2 * norm_sq).exp();
        for j in (i + 1)..n {
            let mut dist_sq = 0.0_f64;
            for d in 0..p {
                let diff = z[(i, d)] - z[(j, d)];
                dist_sq += diff * diff;
            }
            term1_sum += 2.0 * (-half_b2 * dist_sq).exp();
        }
    }

    let t_stat = (term1_sum / nf - 2.0 * (1.0 + b2).powf(-0.5 * pf) * term2_sum
        + nf * (1.0 + 2.0 * b2).powf(-0.5 * pf))
    .max(0.0);

    // Henze-Zirkler (1990) Eq. (2.10)-(2.11) lognormal null parameters
    let a = 1.0 + 2.0 * b2;
    let mu_hz = 1.0
        - a.powf(-0.5 * pf) * (1.0 + (pf * b2) / a + (pf * (pf + 2.0) * b2 * b2) / (2.0 * a * a));
    let wb = (1.0 + b2) * (1.0 + 3.0 * b2);
    let b4 = b2 * b2;
    let b8 = b4 * b4;
    let var_hz = (2.0 * (1.0 + 4.0 * b2).powf(-0.5 * pf)
        + 2.0
            * a.powf(-pf)
            * (1.0 + (2.0 * pf * b4) / (a * a) + (3.0 * pf * (pf + 2.0) * b8) / (4.0 * a.powi(4)))
        - 4.0
            * wb.powf(-0.5 * pf)
            * (1.0 + (3.0 * pf * b4) / (2.0 * wb) + (pf * (pf + 2.0) * b8) / (2.0 * wb * wb)))
        .max(1e-30);

    let mu_sq = (mu_hz * mu_hz).max(1e-30);
    let lognorm_mu = (mu_sq / (var_hz + mu_sq).sqrt()).ln();
    let lognorm_sigma = (var_hz / mu_sq).ln_1p().sqrt();
    let p_value = if t_stat <= 0.0 {
        1.0
    } else {
        norm_sf((t_stat.ln() - lognorm_mu) / lognorm_sigma).clamp(0.0, 1.0)
    };

    Ok(HenzeZirklerResult {
        statistic: t_stat,
        beta,
        p_value,
        lognorm_mu,
        lognorm_sigma,
    })
}

// ============================================================================
// 4. Linear & Quadratic Discriminant Analysis (LDA & QDA)
// ============================================================================

/// Regularized Linear Discriminant Analysis (shared covariance with optional Ledoit–Wolf-style
/// diagonal shrinkage $\hat{\Sigma} = (1 - \gamma) S_w + \gamma \frac{\operatorname{tr}(S_w)}{p} I_p$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdaModel {
    /// Sorted unique class labels.
    pub classes: Vec<usize>,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Empirical class prior probabilities $\hat{\pi}_k$.
    pub priors: Vec<f64>,
    /// Class means matrix ($K \times p$, row $k$ is $\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Pooled (optionally shrunk) within-class covariance matrix $\hat{\Sigma} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Linear discriminant weight matrix $W \in \mathbb{R}^{K \times p}$ (row $k$ is $\hat{\Sigma}^{-1}\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub coef: Mat<f64>,
    /// Linear discriminant intercepts $b_k = -\frac{1}{2}\hat{\mu}_k^\top \hat{\Sigma}^{-1}\hat{\mu}_k + \ln\hat{\pi}_k$.
    pub intercept: Vec<f64>,
    /// Shrinkage intensity $\gamma \in [0, 1]$ applied to the pooled covariance.
    pub shrinkage: f64,
}

impl LdaModel {
    /// Fit LDA on $n \times p$ feature matrix `x` and integer class labels `y`.
    ///
    /// Pass `shrinkage = None` (or `Some(0.0)`) for classical unregularized LDA, or
    /// `Some(gamma)` with $\gamma \in [0, 1]$ to shrink $S_w$ toward $\frac{\operatorname{tr}(S_w)}{p} I_p$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
    /// [`SoError::InsufficientObservations`], [`SoError::SingularMatrix`], or [`SoError::NonFiniteInput`].
    pub fn fit(x: MatRef<'_, f64>, y: &[usize], shrinkage: Option<f64>) -> SoResult<Self> {
        validate_data_mat("LdaModel::fit", x, 3, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "LdaModel::fit y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        let gamma = shrinkage.unwrap_or(0.0);
        validate_probability("LdaModel::shrinkage", gamma)?;

        let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &label) in y.iter().enumerate() {
            buckets.entry(label).or_default().push(i);
        }
        let k_classes = buckets.len();
        if k_classes < 2 {
            return Err(SoError::InvalidInput(format!(
                "LdaModel::fit requires at least 2 classes, got {k_classes}"
            )));
        }
        if n <= k_classes {
            return Err(SoError::InsufficientObservations {
                context: "LdaModel::fit (need n > n_classes)".to_owned(),
                required: k_classes + 1,
                actual: n,
            });
        }

        let classes: Vec<usize> = buckets.keys().copied().collect();
        let mut priors = Vec::with_capacity(k_classes);
        let mut means = Mat::<f64>::zeros(k_classes, p);
        let mut sw = Mat::<f64>::zeros(p, p);
        let nf = n as f64;

        for (c_idx, rows) in buckets.values().enumerate() {
            let nk = rows.len() as f64;
            priors.push(nk / nf);
            for &r in rows {
                for j in 0..p {
                    means[(c_idx, j)] += x[(r, j)] / nk;
                }
            }
            for &r in rows {
                for j in 0..p {
                    let dj = x[(r, j)] - means[(c_idx, j)];
                    for i in 0..p {
                        sw[(i, j)] += (x[(r, i)] - means[(c_idx, i)]) * dj;
                    }
                }
            }
        }

        let denom = (n - k_classes) as f64;
        let mut trace_sw = 0.0_f64;
        for j in 0..p {
            for i in 0..p {
                sw[(i, j)] /= denom;
            }
            trace_sw += sw[(j, j)];
        }
        let mu_iso = trace_sw / (p as f64);
        let mut covariance = Mat::from_fn(p, p, |i, j| {
            if i == j {
                (1.0 - gamma) * sw[(i, i)] + gamma * mu_iso
            } else {
                (1.0 - gamma) * sw[(i, j)]
            }
        });
        symmetrize(&mut covariance);

        let chol = CholeskySolver::factor(covariance.as_ref())?;
        let mut coef = Mat::<f64>::zeros(k_classes, p);
        let mut intercept = vec![0.0_f64; k_classes];
        let mut mu_buf = vec![0.0_f64; p];

        for (k, slot) in intercept.iter_mut().enumerate() {
            for (j, m_slot) in mu_buf.iter_mut().enumerate() {
                *m_slot = means[(k, j)];
            }
            let w_k = chol.solve(col_ref_from_slice(&mu_buf))?;
            let mut quad = 0.0_f64;
            for j in 0..p {
                coef[(k, j)] = w_k[j];
                quad += mu_buf[j] * w_k[j];
            }
            *slot = -0.5 * quad + priors[k].ln();
        }

        Ok(Self {
            classes,
            n_features: p,
            priors,
            means,
            covariance,
            coef,
            intercept,
            shrinkage: gamma,
        })
    }

    /// Compute posterior class probabilities ($m \times K$) using log-space `logsumexp`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "LdaModel::predict_proba columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("LdaModel::predict_proba", x)?;
        let n = x.nrows();
        let k_classes = self.classes.len();
        let mut probs = Mat::<f64>::zeros(n, k_classes);
        let mut logits = vec![0.0_f64; k_classes];

        for i in 0..n {
            for (k, l_slot) in logits.iter_mut().enumerate() {
                let mut acc = self.intercept[k];
                for j in 0..self.n_features {
                    acc += self.coef[(k, j)] * x[(i, j)];
                }
                *l_slot = acc;
            }
            let lse = logsumexp(&logits);
            for (k, &lg) in logits.iter().enumerate() {
                probs[(i, k)] = (lg - lse).exp();
            }
        }
        Ok(probs)
    }

    /// Predict the highest-posterior class label for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`LdaModel::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        let mut out = Vec::with_capacity(x.nrows());
        for i in 0..x.nrows() {
            let mut best_k = 0usize;
            let mut best_p = probs[(i, 0)];
            for k in 1..self.classes.len() {
                if probs[(i, k)] > best_p {
                    best_p = probs[(i, k)];
                    best_k = k;
                }
            }
            out.push(self.classes[best_k]);
        }
        Ok(out)
    }
}

/// Regularized Quadratic Discriminant Analysis with class-specific covariances
/// $\hat{\Sigma}_k = (1 - \gamma) S_k + \gamma \frac{\operatorname{tr}(S_k)}{p} I_p$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdaModel {
    /// Sorted unique class labels.
    pub classes: Vec<usize>,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Empirical class prior probabilities $\hat{\pi}_k$.
    pub priors: Vec<f64>,
    /// Class means matrix ($K \times p$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Class-specific regularized covariance matrices.
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Regularization parameter $\gamma \in [0, 1]$.
    pub reg_param: f64,
}

impl QdaModel {
    /// Fit QDA on $n \times p$ feature matrix `x` and integer class labels `y`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::InvalidInput`],
    /// [`SoError::InsufficientObservations`] if any class has fewer than 2 samples,
    /// [`SoError::SingularMatrix`] if any regularized class covariance is not SPD, or
    /// [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(x: MatRef<'_, f64>, y: &[usize], reg_param: f64) -> SoResult<Self> {
        validate_data_mat("QdaModel::fit", x, 4, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        if y.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "QdaModel::fit y length".to_owned(),
                expected: n,
                actual: y.len(),
            });
        }
        validate_probability("QdaModel::reg_param", reg_param)?;

        let mut buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &label) in y.iter().enumerate() {
            buckets.entry(label).or_default().push(i);
        }
        let k_classes = buckets.len();
        if k_classes < 2 {
            return Err(SoError::InvalidInput(format!(
                "QdaModel::fit requires at least 2 classes, got {k_classes}"
            )));
        }

        let classes: Vec<usize> = buckets.keys().copied().collect();
        let mut priors = Vec::with_capacity(k_classes);
        let mut means = Mat::<f64>::zeros(k_classes, p);
        let mut covariances = Vec::with_capacity(k_classes);
        let nf = n as f64;

        for (c_idx, (&label, rows)) in buckets.iter().enumerate() {
            let nk = rows.len();
            if nk < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("QdaModel::fit class {label}"),
                    required: 2,
                    actual: nk,
                });
            }
            let nkf = nk as f64;
            priors.push(nkf / nf);
            for &r in rows {
                for j in 0..p {
                    means[(c_idx, j)] += x[(r, j)] / nkf;
                }
            }
            let mut sk = Mat::<f64>::zeros(p, p);
            for &r in rows {
                for j in 0..p {
                    let dj = x[(r, j)] - means[(c_idx, j)];
                    for i in 0..p {
                        sk[(i, j)] += (x[(r, i)] - means[(c_idx, i)]) * dj;
                    }
                }
            }
            let denom = (nk - 1) as f64;
            let mut tr = 0.0_f64;
            for j in 0..p {
                for i in 0..p {
                    sk[(i, j)] /= denom;
                }
                tr += sk[(j, j)];
            }
            let iso = tr / (p as f64);
            let mut reg_sk = Mat::from_fn(p, p, |i, j| {
                if i == j {
                    (1.0 - reg_param) * sk[(i, i)] + reg_param * iso
                } else {
                    (1.0 - reg_param) * sk[(i, j)]
                }
            });
            symmetrize(&mut reg_sk);
            // Verify SPD up front
            let _ = CholeskySolver::factor(reg_sk.as_ref())?;
            covariances.push(reg_sk);
        }

        Ok(Self {
            classes,
            n_features: p,
            priors,
            means,
            covariances,
            reg_param,
        })
    }

    /// Compute posterior class probabilities ($m \times K$) via log-space quadratic discriminants.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "QdaModel::predict_proba columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("QdaModel::predict_proba", x)?;
        let n = x.nrows();
        let p = self.n_features;
        let k_classes = self.classes.len();

        let mut chols = Vec::with_capacity(k_classes);
        let mut log_dets = Vec::with_capacity(k_classes);
        for cov in &self.covariances {
            let chol = CholeskySolver::factor(cov.as_ref())?;
            log_dets.push(chol.log_det());
            chols.push(chol);
        }

        let mut probs = Mat::<f64>::zeros(n, k_classes);
        let mut logits = vec![0.0_f64; k_classes];
        let mut diff = vec![0.0_f64; p];

        for i in 0..n {
            for (k, logit_slot) in logits.iter_mut().enumerate() {
                for (j, d_slot) in diff.iter_mut().enumerate() {
                    *d_slot = x[(i, j)] - self.means[(k, j)];
                }
                let z = chols[k].solve_lower(col_ref_from_slice(&diff))?;
                let quad: f64 = z.iter().map(|&v| v * v).sum();
                *logit_slot = self.priors[k].ln() - 0.5 * (log_dets[k] + quad);
            }
            let lse = logsumexp(&logits);
            for (k, &lg) in logits.iter().enumerate() {
                probs[(i, k)] = (lg - lse).exp();
            }
        }
        Ok(probs)
    }

    /// Predict the highest-posterior class label for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`QdaModel::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        let mut out = Vec::with_capacity(x.nrows());
        for i in 0..x.nrows() {
            let mut best_k = 0usize;
            let mut best_p = probs[(i, 0)];
            for k in 1..self.classes.len() {
                if probs[(i, k)] > best_p {
                    best_p = probs[(i, k)];
                    best_k = k;
                }
            }
            out.push(self.classes[best_k]);
        }
        Ok(out)
    }
}

// ============================================================================
// 5. Gaussian Mixture Models (k-means++ Seeded Log-Space EM + AIC/BIC/ICL)
// ============================================================================

/// Covariance parameterization for [`GaussianMixture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GmmCovType {
    /// Each component has its own unconstrained full $p \times p$ covariance matrix.
    #[default]
    Full,
    /// All components share one tied $p \times p$ covariance matrix.
    Tied,
    /// Each component has its own diagonal covariance matrix.
    Diag,
    /// Each component has its own isotropic spherical variance $\sigma_k^2 I_p$.
    Spherical,
}

/// Configuration for [`GaussianMixture::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GmmConfig {
    /// Maximum EM iterations per restart (default `200`).
    pub max_iter: usize,
    /// Absolute log-likelihood improvement convergence tolerance (default `1e-6`).
    pub tol: f64,
    /// Non-negative diagonal regularization $\epsilon I_p$ ensuring SPD covariances (default `1e-6`).
    pub reg_covar: f64,
    /// Number of deterministic $k$-means++ restarts evaluated in parallel (default `5`).
    pub n_init: usize,
    /// Deterministic PRNG seed for $k$-means++ initialization (default `42`).
    pub seed: u64,
}

impl Default for GmmConfig {
    fn default() -> Self {
        Self {
            max_iter: 200,
            tol: 1e-6,
            reg_covar: 1e-6,
            n_init: 5,
            seed: 42,
        }
    }
}

/// Fitted Gaussian Mixture Model with exact log-likelihood, AIC, BIC, and Integrated
/// Completed Likelihood (ICL).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianMixture {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of features $p$.
    pub n_features: usize,
    /// Number of mixture components $K$.
    pub n_components: usize,
    /// Covariance structure.
    pub cov_type: GmmCovType,
    /// Component mixing weights $\hat{\pi}_1, \dots, \hat{\pi}_K$ summing to `1.0`.
    pub weights: Vec<f64>,
    /// Component means ($K \times p$, row $k$ is $\hat{\mu}_k$).
    #[serde(with = "serde_mat")]
    pub means: Mat<f64>,
    /// Component covariance matrices ($K$ matrices of shape $p \times p$, uniform across types).
    #[serde(with = "serde_vec_mat")]
    pub covariances: Vec<Mat<f64>>,
    /// Maximized marginal log-likelihood $\ell = \sum_{i=1}^n \ln \sum_{k=1}^K \hat{\pi}_k \mathcal{N}(x_i \mid \hat{\mu}_k, \hat{\Sigma}_k)$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 2 d$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + d \ln n$).
    pub bic: f64,
    /// Integrated Completed Likelihood ($\text{ICL} = \text{BIC} - 2 \sum_{i,k} r_{ik} \ln r_{ik} \ge \text{BIC}$).
    pub icl: f64,
    /// Number of EM iterations executed by the winning restart.
    pub iterations: usize,
    /// Whether the winning restart converged within `tol`.
    pub converged: bool,
}

struct GmmRunResult {
    weights: Vec<f64>,
    means: Mat<f64>,
    covariances: Vec<Mat<f64>>,
    log_likelihood: f64,
    entropy: f64,
    iterations: usize,
    converged: bool,
}

fn kmeans_plus_plus_init(x: MatRef<'_, f64>, k: usize, rng: &mut SoRng) -> Mat<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let mut centers = Mat::<f64>::zeros(k, p);

    let first = ((rng.next_f64() * (n as f64)) as usize).min(n - 1);
    for j in 0..p {
        centers[(0, j)] = x[(first, j)];
    }

    let mut min_dist_sq = vec![f64::INFINITY; n];
    for c in 1..k {
        let mut total = 0.0_f64;
        for (i, d_slot) in min_dist_sq.iter_mut().enumerate() {
            let mut d2 = 0.0_f64;
            for j in 0..p {
                let diff = x[(i, j)] - centers[(c - 1, j)];
                d2 += diff * diff;
            }
            if d2 < *d_slot {
                *d_slot = d2;
            }
            total += *d_slot;
        }
        let chosen = if total > 0.0 && total.is_finite() {
            let target = rng.next_f64() * total;
            let mut acc = 0.0_f64;
            let mut idx = n - 1;
            for (i, &d2) in min_dist_sq.iter().enumerate() {
                acc += d2;
                if acc >= target {
                    idx = i;
                    break;
                }
            }
            idx
        } else {
            ((rng.next_f64() * (n as f64)) as usize).min(n - 1)
        };
        for j in 0..p {
            centers[(c, j)] = x[(chosen, j)];
        }
    }
    centers
}

fn gmm_log_weighted_prob(
    x: MatRef<'_, f64>,
    weights: &[f64],
    means: MatRef<'_, f64>,
    covs: &[Mat<f64>],
    cov_type: GmmCovType,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let k_comp = weights.len();
    let const_term = -(p as f64) * HALF_LN_2PI;
    let mut log_wp = Mat::<f64>::zeros(n, k_comp);

    match cov_type {
        GmmCovType::Diag | GmmCovType::Spherical => {
            for (k, (&wk, cov_k)) in weights.iter().zip(covs.iter()).enumerate() {
                let log_w = wk.max(1e-300).ln();
                let mut log_det = 0.0_f64;
                let mut inv_var = vec![0.0_f64; p];
                for (j, slot) in inv_var.iter_mut().enumerate() {
                    let v = cov_k[(j, j)].max(1e-12);
                    log_det += v.ln();
                    *slot = 1.0 / v;
                }
                let base = log_w + const_term - 0.5 * log_det;
                for i in 0..n {
                    let mut quad = 0.0_f64;
                    for (j, &iv) in inv_var.iter().enumerate() {
                        let d = x[(i, j)] - means[(k, j)];
                        quad += d * d * iv;
                    }
                    log_wp[(i, k)] = base - 0.5 * quad;
                }
            }
        }
        GmmCovType::Full | GmmCovType::Tied => {
            let mut diff = vec![0.0_f64; p];
            for (k, (&wk, cov_k)) in weights.iter().zip(covs.iter()).enumerate() {
                let log_w = wk.max(1e-300).ln();
                let chol = cholesky_with_jitter(cov_k.as_ref())?;
                let base = log_w + const_term - 0.5 * chol.log_det();
                for i in 0..n {
                    for (j, slot) in diff.iter_mut().enumerate() {
                        *slot = x[(i, j)] - means[(k, j)];
                    }
                    let z = chol.solve_lower(col_ref_from_slice(&diff))?;
                    let quad: f64 = z.iter().map(|&v| v * v).sum();
                    log_wp[(i, k)] = base - 0.5 * quad;
                }
            }
        }
    }
    Ok(log_wp)
}

fn run_single_gmm_em(
    x: MatRef<'_, f64>,
    k_comp: usize,
    cov_type: GmmCovType,
    config: &GmmConfig,
    mut rng: SoRng,
) -> SoResult<GmmRunResult> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let reg = config.reg_covar;

    // Initialize responsibilities from k-means++ nearest-center assignment
    let centers = kmeans_plus_plus_init(x, k_comp, &mut rng);
    let mut resp = Mat::<f64>::zeros(n, k_comp);
    for i in 0..n {
        let mut best_k = 0usize;
        let mut best_d = f64::INFINITY;
        for k in 0..k_comp {
            let mut d2 = 0.0_f64;
            for j in 0..p {
                let diff = x[(i, j)] - centers[(k, j)];
                d2 += diff * diff;
            }
            if d2 < best_d {
                best_d = d2;
                best_k = k;
            }
        }
        resp[(i, best_k)] = 1.0;
    }

    let mut weights = vec![1.0 / (k_comp as f64); k_comp];
    let mut means = centers;
    let mut covs = vec![Mat::<f64>::identity(p, p); k_comp];

    let m_step = |resp: MatRef<'_, f64>,
                  weights: &mut [f64],
                  means: &mut Mat<f64>,
                  covs: &mut [Mat<f64>]| {
        let mut nk_vec = vec![0.0_f64; k_comp];
        for (k, nk_slot) in nk_vec.iter_mut().enumerate() {
            let mut sum_r = 0.0_f64;
            for i in 0..n {
                sum_r += resp[(i, k)];
            }
            let nk = sum_r.max(1e-10);
            *nk_slot = nk;
            weights[k] = nk / nf;
            for j in 0..p {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += resp[(i, k)] * x[(i, j)];
                }
                means[(k, j)] = acc / nk;
            }
        }
        // Normalize weights strictly to sum to 1
        let w_sum: f64 = weights.iter().sum();
        if w_sum > 0.0 {
            for w in weights.iter_mut() {
                *w /= w_sum;
            }
        }

        match cov_type {
            GmmCovType::Full => {
                for (k, cov_k) in covs.iter_mut().enumerate() {
                    let nk = nk_vec[k];
                    let mut c = Mat::<f64>::zeros(p, p);
                    for i in 0..n {
                        let r = resp[(i, k)];
                        if r > 0.0 {
                            for col in 0..p {
                                let dc = x[(i, col)] - means[(k, col)];
                                let rdc = r * dc;
                                for row in col..p {
                                    c[(row, col)] += (x[(i, row)] - means[(k, row)]) * rdc;
                                }
                            }
                        }
                    }
                    for col in 0..p {
                        for row in col..p {
                            let v = c[(row, col)] / nk;
                            c[(row, col)] = if row == col { v + reg } else { v };
                            c[(col, row)] = c[(row, col)];
                        }
                    }
                    *cov_k = c;
                }
            }
            GmmCovType::Tied => {
                let mut c = Mat::<f64>::zeros(p, p);
                for k in 0..k_comp {
                    for i in 0..n {
                        let r = resp[(i, k)];
                        if r > 0.0 {
                            for col in 0..p {
                                let dc = x[(i, col)] - means[(k, col)];
                                let rdc = r * dc;
                                for row in col..p {
                                    c[(row, col)] += (x[(i, row)] - means[(k, row)]) * rdc;
                                }
                            }
                        }
                    }
                }
                for col in 0..p {
                    for row in col..p {
                        let v = c[(row, col)] / nf;
                        c[(row, col)] = if row == col { v + reg } else { v };
                        c[(col, row)] = c[(row, col)];
                    }
                }
                for cov_k in covs.iter_mut() {
                    *cov_k = c.clone();
                }
            }
            GmmCovType::Diag => {
                for (k, cov_k) in covs.iter_mut().enumerate() {
                    let nk = nk_vec[k];
                    let mut c = Mat::<f64>::zeros(p, p);
                    for j in 0..p {
                        let mut acc = 0.0_f64;
                        for i in 0..n {
                            let d = x[(i, j)] - means[(k, j)];
                            acc += resp[(i, k)] * d * d;
                        }
                        c[(j, j)] = acc / nk + reg;
                    }
                    *cov_k = c;
                }
            }
            GmmCovType::Spherical => {
                for (k, cov_k) in covs.iter_mut().enumerate() {
                    let nk = nk_vec[k];
                    let mut acc = 0.0_f64;
                    for i in 0..n {
                        let r = resp[(i, k)];
                        if r > 0.0 {
                            let mut d2 = 0.0_f64;
                            for j in 0..p {
                                let d = x[(i, j)] - means[(k, j)];
                                d2 += d * d;
                            }
                            acc += r * d2;
                        }
                    }
                    let var_k = acc / (nk * (p as f64)) + reg;
                    let mut c = Mat::<f64>::zeros(p, p);
                    for j in 0..p {
                        c[(j, j)] = var_k;
                    }
                    *cov_k = c;
                }
            }
        }
    };

    // Initial M-step from k-means++ assignment
    m_step(resp.as_ref(), &mut weights, &mut means, &mut covs);

    let mut prev_ll = f64::NEG_INFINITY;
    let mut log_likelihood = f64::NEG_INFINITY;
    let mut entropy = 0.0_f64;
    let mut converged = false;
    let mut iterations = 0usize;
    let mut row_buf = vec![0.0_f64; k_comp];

    for iter in 0..config.max_iter {
        iterations = iter + 1;
        // E-step in log space
        let log_wp = gmm_log_weighted_prob(x, &weights, means.as_ref(), &covs, cov_type)?;
        let mut ll = 0.0_f64;
        let mut ent = 0.0_f64;
        for i in 0..n {
            for (k, slot) in row_buf.iter_mut().enumerate() {
                *slot = log_wp[(i, k)];
            }
            let lse = logsumexp(&row_buf);
            ll += lse;
            for (k, &v) in row_buf.iter().enumerate() {
                let log_r = v - lse;
                let r = log_r.exp();
                resp[(i, k)] = r;
                if r > 1e-300 {
                    ent -= r * log_r;
                }
            }
        }
        log_likelihood = ll;
        entropy = ent;

        if iter > 0 && (ll - prev_ll).abs() <= config.tol {
            converged = true;
            break;
        }
        prev_ll = ll;

        // M-step
        m_step(resp.as_ref(), &mut weights, &mut means, &mut covs);
    }

    Ok(GmmRunResult {
        weights,
        means,
        covariances: covs,
        log_likelihood,
        entropy,
        iterations,
        converged,
    })
}

impl GaussianMixture {
    /// Fit a Gaussian Mixture Model via multi-start $k$-means++ seeded EM.
    ///
    /// Restarts run in parallel via Rayon over independent deterministic streams derived from
    /// `config.seed`, returning bit-reproducible results independent of thread scheduling.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n < K$, [`SoError::InvalidInput`] on
    /// invalid configuration or $K == 0$, or [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        cov_type: GmmCovType,
        config: &GmmConfig,
    ) -> SoResult<Self> {
        validate_data_mat("GaussianMixture::fit", x, 2, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        if n_components == 0 || n_components > n {
            return Err(SoError::InvalidInput(format!(
                "GaussianMixture::fit: n_components must be in 1..={n}, got {n_components}"
            )));
        }
        if config.max_iter == 0 || config.n_init == 0 {
            return Err(SoError::InvalidInput(
                "GaussianMixture::fit: max_iter and n_init must be at least 1".to_owned(),
            ));
        }
        validate_non_negative("GmmConfig::tol", config.tol)?;
        validate_positive("GmmConfig::reg_covar", config.reg_covar)?;

        let streams = SoRng::seed(config.seed).split_streams(config.n_init);
        let x_owned = x.to_owned_mat();
        let runs: Vec<SoResult<GmmRunResult>> = streams
            .into_par_iter()
            .map(|rng| run_single_gmm_em(x_owned.as_ref(), n_components, cov_type, config, rng))
            .collect();

        let mut best: Option<GmmRunResult> = None;
        for run in runs {
            let res = run?;
            let replace = match &best {
                None => true,
                Some(prev) => res.log_likelihood > prev.log_likelihood,
            };
            if replace {
                best = Some(res);
            }
        }
        let win = best.ok_or_else(|| {
            SoError::NumericalInstability(
                "GaussianMixture::fit produced no valid EM run".to_owned(),
            )
        })?;

        let cov_params = match cov_type {
            GmmCovType::Full => n_components * (p * (p + 1)) / 2,
            GmmCovType::Tied => (p * (p + 1)) / 2,
            GmmCovType::Diag => n_components * p,
            GmmCovType::Spherical => n_components,
        };
        let n_params = (n_components - 1) + n_components * p + cov_params;
        let (aic, bic) = aic_bic(win.log_likelihood, n_params, n);
        let icl = bic + 2.0 * win.entropy;

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            cov_type,
            weights: win.weights,
            means: win.means,
            covariances: win.covariances,
            log_likelihood: win.log_likelihood,
            aic,
            bic,
            icl,
            iterations: win.iterations,
            converged: win.converged,
        })
    }

    /// Compute per-sample log density $\ln p(x_i) = \ln \sum_{k=1}^K \hat{\pi}_k \mathcal{N}(x_i \mid \hat{\mu}_k, \hat{\Sigma}_k)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn score_samples(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "GaussianMixture::score_samples columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("GaussianMixture::score_samples", x)?;
        let log_wp = gmm_log_weighted_prob(
            x,
            &self.weights,
            self.means.as_ref(),
            &self.covariances,
            self.cov_type,
        )?;
        let mut out = Vec::with_capacity(x.nrows());
        let mut row_buf = vec![0.0_f64; self.n_components];
        for i in 0..x.nrows() {
            for (k, slot) in row_buf.iter_mut().enumerate() {
                *slot = log_wp[(i, k)];
            }
            out.push(logsumexp(&row_buf));
        }
        Ok(out)
    }

    /// Compute posterior responsibility matrix $R \in [0, 1]^{m \times K}$ for observations `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "GaussianMixture::predict_proba columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("GaussianMixture::predict_proba", x)?;
        let log_wp = gmm_log_weighted_prob(
            x,
            &self.weights,
            self.means.as_ref(),
            &self.covariances,
            self.cov_type,
        )?;
        let n = x.nrows();
        let mut probs = Mat::<f64>::zeros(n, self.n_components);
        let mut row_buf = vec![0.0_f64; self.n_components];
        for i in 0..n {
            for (k, slot) in row_buf.iter_mut().enumerate() {
                *slot = log_wp[(i, k)];
            }
            let lse = logsumexp(&row_buf);
            for (k, &v) in row_buf.iter().enumerate() {
                probs[(i, k)] = (v - lse).exp();
            }
        }
        Ok(probs)
    }

    /// Predict the most probable component index `0..K` for each row of `x`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GaussianMixture::predict_proba`].
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<usize>> {
        let probs = self.predict_proba(x)?;
        let mut labels = Vec::with_capacity(x.nrows());
        for i in 0..x.nrows() {
            let mut best_k = 0usize;
            let mut best_p = probs[(i, 0)];
            for k in 1..self.n_components {
                if probs[(i, k)] > best_p {
                    best_p = probs[(i, k)];
                    best_k = k;
                }
            }
            labels.push(best_k);
        }
        Ok(labels)
    }
}

// ============================================================================
// 6. Ledoit–Wolf, OAS & Graphical Lasso (High-Dimensional Cov & Precision)
// ============================================================================

/// Result of an analytical shrinkage covariance estimator ([`ledoit_wolf_cov`],
/// [`ledoit_wolf_cov_pairwise_nan`], or [`oas_cov`]).
///
/// # Degenerate Isotropy Convention
///
/// When $p = 1$, all columns are constant ($X_c \equiv 0$, $\mu = 0$), or the sample
/// covariance is already isotropic ($S = \mu I_p$, so $d_n^2 = 0$), every shrinkage
/// intensity $\rho \in [0, 1]$ produces the identical matrix $\hat{\Sigma} = \mu I_p$.
/// StatOxide canonically reports `shrinkage = 1.0` across all four shrinkage estimators
/// (including [`ledoit_wolf_cov_low_rank`]):
///
/// - **Continuity:** For any non-constant isotropic sample ($p \ge 2, \mu > 0$),
///   $\bar{b}_n^2 \ge \frac{p - 1}{n}\mu^2 > 0$ while $d_n^2 \to 0^+$, so both the
///   Ledoit–Wolf and OAS formulas satisfy the exact continuous limit
///   $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$.
/// - **Woodbury safety:** For [`LowRankLedoitWolfResult`], `shrinkage = 1.0` guarantees
///   `diag_shift = mu > 0` and `factor = 0` on isotropic SPD matrices instead of a
///   singular `diag_shift = 0.0`.
///
/// Note that `scikit-learn`'s `LedoitWolf` reports `0.0` in this degenerate case (jumping
/// discontinuously from `1.0` to `0.0` at $d_n^2 = 0$); both implementations return the
/// same covariance matrix $\hat{\Sigma} = \mu I_p$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShrinkageCovResult {
    /// Shrunk covariance estimate $\hat{\Sigma} = (1 - \hat{\rho}) S + \hat{\rho} \mu I_p$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Optimal shrinkage intensity $\hat{\rho} \in [0, 1]$ (canonically `1.0` when $p = 1$,
    /// all columns are constant, or $S = \mu I_p$ within numerical isotropy tolerance).
    pub shrinkage: f64,
    /// Isotropic target scale $\mu = \operatorname{tr}(S) / p$.
    pub target_scale: f64,
}

/// Exact power-of-two scale extractor $2^{\lfloor \log_2 v \rfloor}$ for finite $v > 0$,
/// supporting both IEEE-754 normals and subnormals with zero mantissa rounding.
#[inline]
fn exact_pow2_scale(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = v.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

/// Exact power-of-two factor $2^{-512}$ for pre-scaling near-`f64::MAX` matrices.
const POW2_NEG_512: f64 = f64::from_bits(((1023 - 512) as u64) << 52);

/// Exact power-of-two factor $2^{+512}$ inverse to [`POW2_NEG_512`].
const POW2_POS_512: f64 = f64::from_bits(((1023 + 512) as u64) << 52);

/// Center `x` column-wise via pre-scaled, Sterbenz-anchored two-step compensated
/// centering and equilibrate $X_c$ by an exact power of two $s = 2^k$ so
/// $\max_{i,j} |\tilde{X}_{c,ij}| \in [1, 2)$ with zero mantissa rounding.
///
/// Returns `None` if $X_c \equiv 0$ (all columns constant); otherwise returns
/// `Some((x_c_tilde, scale, prescale))` such that original centered data equals
/// `x_c_tilde * scale / prescale`.
fn center_and_equilibrate(x: MatRef<'_, f64>) -> Option<(Mat<f64>, f64, f64)> {
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;

    let mut global_max_abs = 0.0_f64;
    for j in 0..p {
        for i in 0..n {
            let a = x[(i, j)].abs();
            if a > global_max_abs {
                global_max_abs = a;
            }
        }
    }
    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    let mut x_c = Mat::<f64>::zeros(n, p);
    let mut max_abs = 0.0_f64;

    for j in 0..p {
        let mut min_v = x[(0, j)];
        let mut max_v = x[(0, j)];
        for i in 1..n {
            let v = x[(i, j)];
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        if min_v == max_v {
            continue;
        }

        let min_s = min_v * px;
        let max_s = max_v * px;
        let anchor = if min_s > 0.0 && max_s <= 2.0 * min_s {
            min_s
        } else if max_s < 0.0 && min_s >= 2.0 * max_s {
            max_s
        } else {
            0.0
        };

        // Two-pass compensated mean on Sterbenz-anchored pre-scaled column values.
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for i in 0..n {
            let y = x[(i, j)] * px - anchor;
            let t = sum + y;
            if sum.abs() >= y.abs() {
                comp += (sum - t) + y;
            } else {
                comp += (y - t) + sum;
            }
            sum = t;
        }
        let mu0 = (sum + comp) / nf;

        let mut resid = 0.0_f64;
        let mut rcomp = 0.0_f64;
        for i in 0..n {
            let d = (x[(i, j)] * px - anchor) - mu0;
            let t = resid + d;
            if resid.abs() >= d.abs() {
                rcomp += (resid - t) + d;
            } else {
                rcomp += (d - t) + resid;
            }
            resid = t;
        }
        let delta = (resid + rcomp) / nf;

        // Two-step subtraction `(y - mu0) - delta` preserves `delta` even under huge offsets.
        for i in 0..n {
            let d = ((x[(i, j)] * px - anchor) - mu0) - delta;
            x_c[(i, j)] = d;
            let a = d.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }

    if max_abs == 0.0 {
        return None;
    }

    let scale = exact_pow2_scale(max_abs);
    for j in 0..p {
        for i in 0..n {
            x_c[(i, j)] /= scale;
        }
    }
    Some((x_c, scale, px))
}

/// Exact analytical $O(n p^2)$ Ledoit–Wolf (2004) optimal shrinkage covariance estimator
/// toward the scaled identity target $\mu I_p$.
///
/// Uses exact power-of-two equilibration on centered data and a cancellation-free direct
/// anisotropy norm so shrinkage intensity is scale-invariant and covariance estimates are
/// scale-equivariant across $c \in [10^{-100}, 10^{+100}]$.
///
/// Matches `scikit-learn`'s `ledoit_wolf` to machine precision on non-isotropic data.
/// On $p = 1$, exact/numerical isotropy ($S = \mu I_p$), or all-constant inputs
/// ($X_c \equiv 0, \mu = 0$), StatOxide canonically reports `shrinkage = 1.0` — the exact
/// continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$ (whereas `scikit-learn` jumps
/// discontinuously to `0.0`; both return the identical matrix $\hat{\Sigma} = \mu I_p$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
/// $p == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if the rescaled covariance or target scale overflows `f64::MAX`.
pub fn ledoit_wolf_cov(x: MatRef<'_, f64>) -> SoResult<ShrinkageCovResult> {
    validate_data_mat("ledoit_wolf_cov", x, 2, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;

    let Some((x_c, scale, px)) = center_and_equilibrate(x) else {
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(p, p),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    let mut s_tilde = gram_xtx(x_c.as_ref())?;
    let mut tr_s = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            s_tilde[(i, j)] /= nf;
        }
        tr_s += s_tilde[(j, j)];
    }

    let mu_tilde = tr_s / pf;
    let mut d_aniso = 0.0_f64;
    for j in 0..p {
        let dj = s_tilde[(j, j)] - mu_tilde;
        d_aniso += dj * dj;
        for i in (j + 1)..p {
            let v = s_tilde[(i, j)];
            d_aniso += 2.0 * v * v;
        }
    }
    let s_frob_sq = d_aniso + pf * mu_tilde * mu_tilde;
    let delta2 = d_aniso / pf;
    let tau_iso = (pf * f64::EPSILON * mu_tilde).powi(2);

    // Exact identity: sum_k ||x_k x_k^T - S||_F^2 = sum_k ||x_k||_2^4 - n ||S||_F^2
    let mut sum_norm4 = 0.0_f64;
    for i in 0..n {
        let mut r2 = 0.0_f64;
        for j in 0..p {
            let v = x_c[(i, j)];
            r2 += v * v;
        }
        sum_norm4 += r2 * r2;
    }
    let beta_bar2 = ((sum_norm4 - nf * s_frob_sq) / (nf * nf * pf)).max(0.0);
    let shrinkage = if p == 1 || delta2 <= tau_iso {
        1.0
    } else {
        (beta_bar2.min(delta2) / delta2).clamp(0.0, 1.0)
    };

    let mut covariance = Mat::from_fn(p, p, |i, j| {
        let v = if i == j {
            (1.0 - shrinkage) * s_tilde[(i, i)] + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_tilde[(i, j)]
        };
        unscale_cov_entry(v, scale, px)
    });
    symmetrize(&mut covariance);
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov: covariance overflows f64 range".to_owned(),
        ));
    }

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Factorized $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance representation:
/// $\hat{\Sigma} = \texttt{diag\_shift} \cdot I_N + \texttt{factor}^\top \texttt{factor}$,
/// where `diag_shift = shrinkage * target_scale` and `factor` is $T \times N$.
///
/// Reconstructing the dense matrix $\hat{\Sigma}$ is unnecessary for portfolio / ridge /
/// Woodbury solves that consume the low-rank factor directly; whenever formed,
/// `diag_shift * I_N + factor^T * factor` matches [`ledoit_wolf_cov`] to machine precision.
///
/// # Degenerate Isotropy & Woodbury Invariant
///
/// When $N = 1$, all columns are constant ($X_c \equiv 0$, $\mu = 0$), or $S = \mu I_N$
/// within numerical isotropy tolerance, StatOxide canonically reports `shrinkage = 1.0`
/// (matching the continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$, whereas
/// `scikit-learn` reports `0.0`). On non-constant isotropic data ($\mu > 0$), this
/// guarantees `diag_shift = mu > 0` and `factor = 0`, keeping downstream
/// Sherman–Morrison–Woodbury inversions
/// $\hat{\Sigma}^{-1} = d^{-1} I_N - d^{-2} F^\top (I_T + d^{-1} F F^\top)^{-1} F$
/// well-conditioned ($\kappa = 1$) rather than dividing by `diag_shift = 0.0`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowRankLedoitWolfResult {
    /// Scaled centered factor $\sqrt{(1 - \hat{\rho}) / T} \, X_c \in \mathbb{R}^{T \times N}$
    /// (identically zero when `shrinkage == 1.0`, including isotropic and $N = 1$ inputs).
    #[serde(with = "serde_mat")]
    pub factor: Mat<f64>,
    /// Isotropic diagonal shift $\hat{\rho} \, \mu$ (equals $\mu > 0$ on isotropic SPD
    /// covariance so Woodbury solvers never invert `diag_shift == 0.0`, and `0.0` on
    /// all-constant zero-variance inputs).
    pub diag_shift: f64,
    /// Optimal shrinkage intensity $\hat{\rho} \in [0, 1]$ (canonically `1.0` when $N = 1$,
    /// all columns are constant, or $S = \mu I_N$ within numerical isotropy tolerance).
    pub shrinkage: f64,
    /// Isotropic target scale $\mu = \operatorname{tr}(S) / N$.
    pub target_scale: f64,
}

#[inline]
fn unscale_cov_entry(v: f64, scale: f64, px: f64) -> f64 {
    let s1 = (v * scale) * scale;
    if px == 1.0 {
        s1
    } else {
        (s1 * POW2_POS_512) * POW2_POS_512
    }
}

/// Compact $O(T^2 N)$ Ledoit–Wolf (2004) shrinkage covariance estimator using the dual
/// $T \times T$ Gram matrix $K = X_c X_c^\top$, never allocating an $N \times N$ covariance
/// matrix when $N \ge T$.
///
/// Computes the exact Ledoit–Wolf shrinkage weight $\hat{\rho}$ and isotropic target scale $\mu$
/// from the dual invariants $\operatorname{tr}(S) = \frac{1}{T}\operatorname{tr}(K)$,
/// $\|S\|_F^2 = \frac{1}{T^2}\|K\|_F^2$, and $\sum_t \|x_{c,t}\|_2^4 = \sum_t K_{tt}^2$,
/// returning the low-rank-plus-diagonal factor representation
/// $\hat{\Sigma} = \texttt{diag\_shift} \cdot I_N + \texttt{factor}^\top \texttt{factor}$.
///
/// Uses exact power-of-two equilibration on centered data for scale equivariance across
/// $c \in [10^{-100}, 10^{+100}]$, and falls back to the direct $O(N^2)$ anisotropy sum only
/// in the small-$N$ near-isotropic regime ($N \le T - 1$ and $\tilde{\delta}^2 \le 10^{-12}\tilde{\mu}^2$).
///
/// On $N = 1$, exact/numerical isotropy ($S = \mu I_N$), or all-constant inputs, canonically
/// reports `shrinkage = 1.0` (continuous limit $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$, vs.
/// `scikit-learn`'s `0.0`), guaranteeing `diag_shift = target_scale` and `factor = 0` so
/// downstream Woodbury solvers stay non-singular on isotropic SPD matrices.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $T < 2$, [`SoError::InvalidInput`] if
/// $N == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if rescaling overflows `f64::MAX`.
pub fn ledoit_wolf_cov_low_rank(x: MatRef<'_, f64>) -> SoResult<LowRankLedoitWolfResult> {
    validate_data_mat("ledoit_wolf_cov_low_rank", x, 2, 1)?;
    let t_obs = x.nrows();
    let n_vars = x.ncols();
    let tf = t_obs as f64;
    let nf = n_vars as f64;

    let Some((mut factor, scale, px)) = center_and_equilibrate(x) else {
        return Ok(LowRankLedoitWolfResult {
            factor: Mat::<f64>::zeros(t_obs, n_vars),
            diag_shift: 0.0,
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    // Dual T x T Gram matrix K = X_c_tilde * X_c_tilde^T (O(T^2 N) flops, O(T^2) memory).
    let k_mat = gram_xtx(factor.as_ref().transpose())?;
    let mut tr_k = 0.0_f64;
    let mut sum_norm4 = 0.0_f64;
    let mut k_frob_sq = 0.0_f64;
    for t in 0..t_obs {
        let ktt = k_mat[(t, t)];
        tr_k += ktt;
        let ktt2 = ktt * ktt;
        sum_norm4 += ktt2;
        k_frob_sq += ktt2;
        for u in (t + 1)..t_obs {
            let ktu = k_mat[(t, u)];
            k_frob_sq += 2.0 * ktu * ktu;
        }
    }

    let tr_s = tr_k / tf;
    let mut s_frob_sq = k_frob_sq / (tf * tf);
    let mu_tilde = tr_s / nf;
    let mut delta2 = (s_frob_sq / nf - mu_tilde * mu_tilde).max(0.0);

    // Near-isotropic small-N cancellation guard (only when N < T, so N x N < T x T).
    if n_vars < t_obs && delta2 <= 1e-12 * mu_tilde * mu_tilde {
        let s_tilde = gram_xtx(factor.as_ref())?;
        let mut d_aniso = 0.0_f64;
        for j in 0..n_vars {
            let dj = s_tilde[(j, j)] / tf - mu_tilde;
            d_aniso += dj * dj;
            for i in (j + 1)..n_vars {
                let v = s_tilde[(i, j)] / tf;
                d_aniso += 2.0 * v * v;
            }
        }
        delta2 = d_aniso / nf;
        s_frob_sq = d_aniso + nf * mu_tilde * mu_tilde;
    }

    let tau_iso = (nf * f64::EPSILON * mu_tilde).powi(2);
    let beta_bar2 = ((sum_norm4 - tf * s_frob_sq) / (tf * tf * nf)).max(0.0);
    let shrinkage = if n_vars == 1 || delta2 <= tau_iso {
        1.0
    } else {
        (beta_bar2.min(delta2) / delta2).clamp(0.0, 1.0)
    };

    let coeff = ((1.0 - shrinkage) / tf).sqrt();
    let f_scale = if px == 1.0 {
        scale * coeff
    } else {
        (scale * coeff) * POW2_POS_512
    };
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    let diag_shift = shrinkage * target_scale;
    if !f_scale.is_finite() || !target_scale.is_finite() || !diag_shift.is_finite() {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_low_rank: covariance overflows f64 range".to_owned(),
        ));
    }

    for j in 0..n_vars {
        for i in 0..t_obs {
            factor[(i, j)] *= f_scale;
        }
    }
    if so_linalg::validate_finite_mat("factor", factor.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_low_rank: scaled factor overflows f64 range".to_owned(),
        ));
    }

    Ok(LowRankLedoitWolfResult {
        factor,
        diag_shift,
        shrinkage,
        target_scale,
    })
}

/// Pairwise-complete NaN-masked Ledoit–Wolf shrinkage covariance estimator toward $\mu I_N$
/// with exact positive-semidefiniteness floor.
///
/// Treats **only `NaN`** as missing (rejecting `±Inf` with [`SoError::NonFiniteInput`]),
/// computes unbiased (`ddof = 1`) pairwise covariances $S_{ij}$ and pairwise variance terms
/// $\hat{v}_{ij}$ over each pair's common observed rows $\mathcal{O}_{ij}$ (requiring
/// $|\mathcal{O}_{ij}| \ge \texttt{min\_periods} \ge 2$), and enforces the exact linear-shrinkage
/// PSD floor
///
/// $$\hat{\rho} = \max\!\left(\hat{\rho}_0,\; \frac{-\lambda_{\min}(S)}{\mu - \lambda_{\min}(S)}\right)$$
///
/// whenever $\lambda_{\min}(S) < 0$ so that $\hat{\Sigma} = (1 - \hat{\rho}) S + \hat{\rho} \mu I_N$
/// is guaranteed positive-semidefinite and algebraically consistent with `shrinkage` and `target_scale`.
///
/// On $N = 1$, exact/numerical isotropy ($S = \mu I_N$), or all-constant columns (after
/// verifying every pairwise overlap $|\mathcal{O}_{ij}| \ge \texttt{min\_periods}$),
/// canonically reports `shrinkage = 1.0` (matching the continuous limit
/// $\lim_{d_n^2 \to 0^+} \hat{\rho} = 1.0$ across all shrinkage estimators, vs.
/// `scikit-learn`'s `0.0`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $N == 0$ or `min_periods < 2`,
/// [`SoError::InsufficientObservations`] if $T < \texttt{min\_periods}$ or any pair $(i, j)$ has
/// fewer than `min_periods` jointly observed rows, [`SoError::NonFiniteInput`] if any entry is
/// `±Inf`, or [`SoError::NumericalInstability`] on overflow.
pub fn ledoit_wolf_cov_pairwise_nan(
    x: MatRef<'_, f64>,
    min_periods: usize,
) -> SoResult<ShrinkageCovResult> {
    let t_obs = x.nrows();
    let n_vars = x.ncols();
    if n_vars == 0 {
        return Err(SoError::InvalidInput(
            "ledoit_wolf_cov_pairwise_nan: matrix must have at least 1 column".to_owned(),
        ));
    }
    if min_periods < 2 {
        return Err(SoError::InvalidInput(format!(
            "ledoit_wolf_cov_pairwise_nan: min_periods must be at least 2, got {min_periods}"
        )));
    }
    if t_obs < min_periods {
        return Err(SoError::InsufficientObservations {
            context: "ledoit_wolf_cov_pairwise_nan".to_owned(),
            required: min_periods,
            actual: t_obs,
        });
    }

    let mut global_max_abs = 0.0_f64;
    let mut col_obs_counts = vec![0usize; n_vars];
    for j in 0..n_vars {
        let mut cnt = 0usize;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "ledoit_wolf_cov_pairwise_nan".to_owned(),
                    index: i * n_vars + j,
                });
            }
            if !v.is_nan() {
                cnt += 1;
                let a = v.abs();
                if a > global_max_abs {
                    global_max_abs = a;
                }
            }
        }
        if cnt < min_periods {
            return Err(SoError::InsufficientObservations {
                context: format!("ledoit_wolf_cov_pairwise_nan column {j}"),
                required: min_periods,
                actual: cnt,
            });
        }
        col_obs_counts[j] = cnt;
    }

    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    // Column-wise observed centering removes large offsets while leaving NaNs untouched
    // and leaving every pairwise deviation (x_{t,i} - mean_{i,(ij)}) mathematically invariant.
    let mut x_eq = Mat::<f64>::from_fn(t_obs, n_vars, |_, _| f64::NAN);
    let mut max_dev = 0.0_f64;
    for j in 0..n_vars {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
        if min_v == max_v {
            for i in 0..t_obs {
                if !x[(i, j)].is_nan() {
                    x_eq[(i, j)] = 0.0;
                }
            }
            continue;
        }
        let min_s = min_v * px;
        let max_s = max_v * px;
        let anchor = if min_s > 0.0 && max_s <= 2.0 * min_s {
            min_s
        } else if max_s < 0.0 && min_s >= 2.0 * max_s {
            max_s
        } else {
            0.0
        };
        let cnt_f = col_obs_counts[j] as f64;
        let mut sum = NeumaierSum::new();
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                sum.add(v * px - anchor);
            }
        }
        let mu0 = sum.sum() / cnt_f;
        let mut resid = NeumaierSum::new();
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                resid.add((v * px - anchor) - mu0);
            }
        }
        let delta = resid.sum() / cnt_f;
        for i in 0..t_obs {
            let v = x[(i, j)];
            if !v.is_nan() {
                let d = ((v * px - anchor) - mu0) - delta;
                x_eq[(i, j)] = d;
                let a = d.abs();
                if a > max_dev {
                    max_dev = a;
                }
            }
        }
    }

    if max_dev == 0.0 {
        // Still validate pairwise overlap counts for all off-diagonal pairs.
        for i in 0..n_vars {
            for j in 0..i {
                let mut overlap = 0usize;
                for t in 0..t_obs {
                    if !x_eq[(t, i)].is_nan() && !x_eq[(t, j)].is_nan() {
                        overlap += 1;
                    }
                }
                if overlap < min_periods {
                    return Err(SoError::InsufficientObservations {
                        context: format!("ledoit_wolf_cov_pairwise_nan pair ({i}, {j})"),
                        required: min_periods,
                        actual: overlap,
                    });
                }
            }
        }
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(n_vars, n_vars),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    }

    let scale = exact_pow2_scale(max_dev);
    for j in 0..n_vars {
        for i in 0..t_obs {
            let v = x_eq[(i, j)];
            if !v.is_nan() {
                x_eq[(i, j)] = v / scale;
            }
        }
    }

    let mut s_tilde = Mat::<f64>::zeros(n_vars, n_vars);
    let mut beta_sum = 0.0_f64;
    let mut common_rows = Vec::with_capacity(t_obs);

    for i in 0..n_vars {
        for j in 0..=i {
            common_rows.clear();
            if i == j {
                for t in 0..t_obs {
                    if !x_eq[(t, i)].is_nan() {
                        common_rows.push(t);
                    }
                }
            } else {
                for t in 0..t_obs {
                    if !x_eq[(t, i)].is_nan() && !x_eq[(t, j)].is_nan() {
                        common_rows.push(t);
                    }
                }
            }
            let n_ij = common_rows.len();
            if n_ij < min_periods {
                return Err(SoError::InsufficientObservations {
                    context: format!("ledoit_wolf_cov_pairwise_nan pair ({i}, {j})"),
                    required: min_periods,
                    actual: n_ij,
                });
            }
            let n_ijf = n_ij as f64;
            let dof = (n_ij - 1) as f64;

            let (mean_i, mean_j) = if i == j {
                let mut s1 = NeumaierSum::new();
                for &t in &common_rows {
                    s1.add(x_eq[(t, i)]);
                }
                let m0 = s1.sum() / n_ijf;
                let mut r1 = NeumaierSum::new();
                for &t in &common_rows {
                    r1.add(x_eq[(t, i)] - m0);
                }
                let m = m0 + r1.sum() / n_ijf;
                (m, m)
            } else {
                let mut si = NeumaierSum::new();
                let mut sj = NeumaierSum::new();
                for &t in &common_rows {
                    si.add(x_eq[(t, i)]);
                    sj.add(x_eq[(t, j)]);
                }
                let mi0 = si.sum() / n_ijf;
                let mj0 = sj.sum() / n_ijf;
                let mut ri = NeumaierSum::new();
                let mut rj = NeumaierSum::new();
                for &t in &common_rows {
                    ri.add(x_eq[(t, i)] - mi0);
                    rj.add(x_eq[(t, j)] - mj0);
                }
                (mi0 + ri.sum() / n_ijf, mj0 + rj.sum() / n_ijf)
            };

            let mut cov_sum = NeumaierSum::new();
            for &t in &common_rows {
                let di = x_eq[(t, i)] - mean_i;
                let dj = if i == j { di } else { x_eq[(t, j)] - mean_j };
                cov_sum.add(di * dj);
            }
            let s_ij = cov_sum.sum() / dof;
            s_tilde[(i, j)] = s_ij;
            s_tilde[(j, i)] = s_ij;

            let c_ij = (dof / n_ijf) * s_ij;
            let mut v_sum = NeumaierSum::new();
            for &t in &common_rows {
                let di = x_eq[(t, i)] - mean_i;
                let dj = if i == j { di } else { x_eq[(t, j)] - mean_j };
                let diff = di * dj - c_ij;
                v_sum.add(diff * diff);
            }
            let v_ij = (n_ijf / (dof * dof * dof)) * v_sum.sum();
            if i == j {
                beta_sum += v_ij;
            } else {
                beta_sum += 2.0 * v_ij;
            }
        }
    }

    let nf = n_vars as f64;
    let mut tr_s = 0.0_f64;
    for i in 0..n_vars {
        tr_s += s_tilde[(i, i)];
    }
    let mu_tilde = tr_s / nf;
    let mut d_aniso = 0.0_f64;
    for j in 0..n_vars {
        let dj = s_tilde[(j, j)] - mu_tilde;
        d_aniso += dj * dj;
        for i in (j + 1)..n_vars {
            let v = s_tilde[(i, j)];
            d_aniso += 2.0 * v * v;
        }
    }
    let delta2 = d_aniso / nf;
    let beta_bar2 = (beta_sum / nf).max(0.0);
    let tau_iso = (nf * f64::EPSILON * mu_tilde).powi(2);

    let rho_0 = if n_vars == 1 || delta2 <= tau_iso {
        1.0
    } else {
        (beta_bar2.min(delta2) / delta2).clamp(0.0, 1.0)
    };

    // Exact linear-shrinkage PSD floor when pairwise-complete S is indefinite.
    let eig = SymEigSolver::factor(s_tilde.as_ref())?;
    let lam_min = eig.eigenvalues()[0];
    let shrinkage = if lam_min < 0.0 {
        if mu_tilde > 0.0 {
            let psd_floor = (-lam_min) / (mu_tilde - lam_min);
            rho_0.max(psd_floor).clamp(0.0, 1.0)
        } else {
            1.0
        }
    } else {
        rho_0
    };

    let mut covariance = Mat::from_fn(n_vars, n_vars, |i, j| {
        let v = if i == j {
            (1.0 - shrinkage) * s_tilde[(i, i)] + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_tilde[(i, j)]
        };
        unscale_cov_entry(v, scale, px)
    });
    symmetrize(&mut covariance);
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "ledoit_wolf_cov_pairwise_nan: covariance overflows f64 range".to_owned(),
        ));
    }

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Causal exponentially weighted moving-average (EWMA) covariance estimator with unbiased
/// reliability weights and optional variance-preserving diagonal shrinkage.
///
/// With decay factor $\lambda = 2^{-1 / h}$ (`half_life = h > 0`) and weights
/// $w_t = \lambda^{T - 1 - t}$ for $t = 0, \dots, T - 1$, computes
///
/// $$\hat{\Sigma}_{\text{EWMA}} = \frac{1}{W_1 - W_2 / W_1}\sum_{t=0}^{T-1} w_t (x_t - \bar{x}_w)(x_t - \bar{x}_w)^\top$$
///
/// using the cancellation-free reliability denominator
/// $D_{\text{rel}} = \frac{2 S_1 + \max(S_1^2 - S_2, 0)}{1 + S_1}$ ($S_1 = \sum_{k=1}^{T-1}\lambda^k$,
/// $S_2 = \sum_{k=1}^{T-1}\lambda^{2k}$) and power-of-two equilibrated GEMM, matching
/// `pandas.DataFrame.ewm(halflife=h, adjust=True).cov()`.
///
/// When `diag_shrinkage > 0`, off-diagonal covariances are shrunk by `(1.0 - diag_shrinkage)`
/// while diagonal variances remain untouched:
/// $\hat{\Sigma}_{\text{shrunk}} = (1 - \alpha)\hat{\Sigma}_{\text{EWMA}} + \alpha\operatorname{diag}(\hat{\Sigma}_{\text{EWMA}})$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $T < 2$, [`SoError::InvalidInput`] if
/// $N == 0$, `half_life <= 0`, or `diag_shrinkage` is outside `[0.0, 1.0]`,
/// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::NumericalInstability`] if
/// `half_life` underflows the decay factor to zero (effective sample size = 1) or rescaling
/// overflows `f64::MAX`.
pub fn ewma_cov(x: MatRef<'_, f64>, half_life: f64, diag_shrinkage: f64) -> SoResult<Mat<f64>> {
    validate_data_mat("ewma_cov", x, 2, 1)?;
    validate_positive("ewma_cov::half_life", half_life)?;
    if !diag_shrinkage.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ewma_cov::diag_shrinkage".to_owned(),
            index: 0,
        });
    }
    if !(0.0..=1.0).contains(&diag_shrinkage) {
        return Err(SoError::InvalidInput(format!(
            "ewma_cov: diag_shrinkage must be in [0, 1], got {diag_shrinkage}"
        )));
    }

    let t_obs = x.nrows();
    let n_vars = x.ncols();
    let mut weights = vec![0.0_f64; t_obs];
    weights[t_obs - 1] = 1.0;

    let mut s1_acc = NeumaierSum::new();
    let mut s2_acc = NeumaierSum::new();
    let decay_rate = std::f64::consts::LN_2 / half_life;
    for k in 1..t_obs {
        let wk = (-(k as f64) * decay_rate).exp();
        weights[t_obs - 1 - k] = wk;
        s1_acc.add(wk);
        s2_acc.add(wk * wk);
    }
    let s1 = s1_acc.sum();
    let s2 = s2_acc.sum();
    if s1 <= 0.0 || !s1.is_finite() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: half_life underflowed decay factor to zero (effective sample size = 1)"
                .to_owned(),
        ));
    }

    let w1 = 1.0 + s1;
    let d_rel = (2.0 * s1 + (s1 * s1 - s2).max(0.0)) / w1;
    if d_rel <= 0.0 || !d_rel.is_finite() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: non-positive reliability denominator".to_owned(),
        ));
    }

    let mut global_max_abs = 0.0_f64;
    for t in 0..t_obs {
        if weights[t] == 0.0 {
            continue;
        }
        for j in 0..n_vars {
            let a = x[(t, j)].abs();
            if a > global_max_abs {
                global_max_abs = a;
            }
        }
    }
    let px = if global_max_abs > 1.0e300 {
        POW2_NEG_512
    } else {
        1.0
    };

    // Anchor each column at its most recent observation x_{T-1,j} (weight 1.0) so weighted
    // deviations stay full-precision even under huge offsets and tiny half_life.
    // Rows whose decay weight underflowed to 0.0 contribute identically zero and are skipped
    // so historical outliers cannot pollute `max_dev` / `scale`.
    let mut dev = Mat::<f64>::zeros(t_obs, n_vars);
    let mut max_dev = 0.0_f64;
    for j in 0..n_vars {
        let anchor = x[(t_obs - 1, j)] * px;
        let mut num = NeumaierSum::new();
        for t in 0..(t_obs - 1) {
            let wt = weights[t];
            if wt > 0.0 {
                num.add(wt * (x[(t, j)] * px - anchor));
            }
        }
        let delta0 = num.sum() / w1;
        let mut rnum = NeumaierSum::new();
        for t in 0..(t_obs - 1) {
            let wt = weights[t];
            if wt > 0.0 {
                rnum.add(wt * ((x[(t, j)] * px - anchor) - delta0));
            }
        }
        rnum.add(-delta0);
        let delta_w = delta0 + rnum.sum() / w1;

        for t in 0..(t_obs - 1) {
            if weights[t] == 0.0 {
                continue;
            }
            let d = (x[(t, j)] * px - anchor) - delta_w;
            dev[(t, j)] = d;
            let a = d.abs();
            if a > max_dev {
                max_dev = a;
            }
        }
        let d_last = -delta_w;
        dev[(t_obs - 1, j)] = d_last;
        let a_last = d_last.abs();
        if a_last > max_dev {
            max_dev = a_last;
        }
    }

    if max_dev == 0.0 {
        return Ok(Mat::<f64>::zeros(n_vars, n_vars));
    }

    let scale = exact_pow2_scale(max_dev);
    let sqrt_d_rel = d_rel.sqrt();
    let mut whitened = Mat::<f64>::zeros(t_obs, n_vars);
    for t in 0..t_obs {
        let wt = weights[t];
        if wt <= 0.0 {
            continue;
        }
        let ratio = wt / d_rel;
        if ratio.is_finite() {
            let row_factor = ratio.sqrt();
            if row_factor > 0.0 {
                for j in 0..n_vars {
                    whitened[(t, j)] = row_factor * (dev[(t, j)] / scale);
                }
            }
        } else {
            // Only possible when d_rel is subnormal and wt == 1.0 (t == T - 1), where
            // dev[(t, j)] = O(S_1) cancels sqrt_d_rel = O(sqrt(S_1)) without overflow.
            let sw = wt.sqrt();
            for j in 0..n_vars {
                whitened[(t, j)] = (sw * (dev[(t, j)] / scale)) / sqrt_d_rel;
            }
        }
    }

    let mut cov = gram_xtx(whitened.as_ref())?;
    let off_factor = 1.0 - diag_shrinkage;
    for j in 0..n_vars {
        for i in 0..n_vars {
            let base = unscale_cov_entry(cov[(i, j)], scale, px);
            cov[(i, j)] = if i == j { base } else { base * off_factor };
        }
    }
    symmetrize(&mut cov);
    if so_linalg::validate_finite_mat("cov", cov.as_ref()).is_err() {
        return Err(SoError::NumericalInstability(
            "ewma_cov: covariance overflows f64 range".to_owned(),
        ));
    }
    Ok(cov)
}

/// Oracle Approximating Shrinkage (OAS — Chen, Wiesel, Eldar & Hero 2010) analytical
/// shrinkage covariance estimator toward $\mu I_p$.
///
/// Implements the exact Chen et al. (2010) Eq. (23) OAS shrinkage formula, including the
/// $(1 - 2/p)\operatorname{tr}(\hat{\Sigma}^2)$ and $(n + 1 - 2/p)$ finite-$p$ terms
/// (note that `scikit-learn`'s `OAS` drops the $2/p$ term). Uses exact power-of-two
/// equilibration and a cancellation-free anisotropy norm for scale equivariance across
/// $c \in [10^{-100}, 10^{+100}]$.
///
/// On $p = 1$, exact/numerical isotropy ($S = \mu I_p$), or all-constant inputs, StatOxide
/// canonically reports `shrinkage = 1.0` — the exact continuous limit
/// $\lim_{d_n^2 \to 0^+} \hat{\rho}_{\text{OAS}} = 1.0$ (with $\hat{\Sigma} = \mu I_p$;
/// note `scikit-learn` reports `0.0` at exact isotropy).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
/// $p == 0$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::NumericalInstability`] if the rescaled covariance or target scale overflows `f64::MAX`.
pub fn oas_cov(x: MatRef<'_, f64>) -> SoResult<ShrinkageCovResult> {
    validate_data_mat("oas_cov", x, 2, 1)?;
    let n = x.nrows();
    let p = x.ncols();
    let nf = n as f64;
    let pf = p as f64;

    let Some((x_c, scale, px)) = center_and_equilibrate(x) else {
        return Ok(ShrinkageCovResult {
            covariance: Mat::<f64>::zeros(p, p),
            shrinkage: 1.0,
            target_scale: 0.0,
        });
    };

    let mut s_tilde = gram_xtx(x_c.as_ref())?;
    let mut tr_s = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            s_tilde[(i, j)] /= nf;
        }
        tr_s += s_tilde[(j, j)];
    }
    let mu_tilde = tr_s / pf;
    let mut d_aniso = 0.0_f64;
    for j in 0..p {
        let dj = s_tilde[(j, j)] - mu_tilde;
        d_aniso += dj * dj;
        for i in (j + 1)..p {
            let v = s_tilde[(i, j)];
            d_aniso += 2.0 * v * v;
        }
    }
    let tr_s2 = d_aniso + pf * mu_tilde * mu_tilde;
    let tr_s_sq = tr_s * tr_s;
    let tau_iso = (pf * f64::EPSILON * mu_tilde).powi(2);

    let shrinkage = if p == 1 || d_aniso <= pf * tau_iso {
        1.0
    } else {
        let num = (1.0 - 2.0 / pf) * tr_s2 + tr_s_sq;
        let den = (nf + 1.0 - 2.0 / pf) * d_aniso;
        (num / den).clamp(0.0, 1.0)
    };

    let mut covariance = Mat::from_fn(p, p, |i, j| {
        let v = if i == j {
            (1.0 - shrinkage) * s_tilde[(i, i)] + shrinkage * mu_tilde
        } else {
            (1.0 - shrinkage) * s_tilde[(i, j)]
        };
        unscale_cov_entry(v, scale, px)
    });
    symmetrize(&mut covariance);
    let target_scale = unscale_cov_entry(mu_tilde, scale, px);
    if !target_scale.is_finite()
        || so_linalg::validate_finite_mat("covariance", covariance.as_ref()).is_err()
    {
        return Err(SoError::NumericalInstability(
            "oas_cov: covariance overflows f64 range".to_owned(),
        ));
    }

    Ok(ShrinkageCovResult {
        covariance,
        shrinkage,
        target_scale,
    })
}

/// Result of Graphical Lasso sparse inverse covariance estimation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphicalLassoResult {
    /// Estimated covariance matrix $\hat{W} = \hat{\Theta}^{-1} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Estimated sparse precision matrix $\hat{\Theta} \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub precision: Mat<f64>,
    /// L1 penalty strength $\alpha \ge 0$ applied to off-diagonal entries of $\Theta$.
    pub alpha: f64,
    /// Primal-dual optimality gap $\operatorname{tr}(S \hat{\Theta}) + \alpha \sum_{i \ne j} |\hat{\Theta}_{ij}| - p$.
    pub dual_gap: f64,
    /// Number of outer block coordinate-descent sweeps completed.
    pub iterations: usize,
    /// Whether the stopping criterion was satisfied before `max_iter`.
    pub converged: bool,
}

#[inline]
fn soft_thresh(z: f64, alpha: f64) -> f64 {
    if z > alpha {
        z - alpha
    } else if z < -alpha {
        z + alpha
    } else {
        0.0
    }
}

/// Graphical Lasso (Friedman, Hastie & Tibshirani 2008) block coordinate descent solving
/// $\min_{\Theta \succ 0} -\ln|\Theta| + \operatorname{tr}(S \Theta) + \alpha \sum_{i \ne j} |\Theta_{ij}|$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `sample_cov` is not square/symmetric, has non-positive
/// diagonal, `alpha < 0`, `tol <= 0`, or `max_iter == 0`; [`SoError::NonFiniteInput`] on
/// non-finite values; or [`SoError::SingularMatrix`] if `alpha == 0` and `sample_cov` is singular.
pub fn graphical_lasso(
    sample_cov: MatRef<'_, f64>,
    alpha: f64,
    tol: f64,
    max_iter: usize,
) -> SoResult<GraphicalLassoResult> {
    validate_square_symmetric("graphical_lasso", sample_cov)?;
    validate_non_negative("graphical_lasso::alpha", alpha)?;
    validate_positive("graphical_lasso::tol", tol)?;
    if max_iter == 0 {
        return Err(SoError::InvalidInput(
            "graphical_lasso: max_iter must be at least 1".to_owned(),
        ));
    }

    let p = sample_cov.nrows();
    let mut max_diag = 0.0_f64;
    for i in 0..p {
        let di = sample_cov[(i, i)];
        if di <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "graphical_lasso: diagonal entry ({i}, {i}) must be strictly positive, got {di}"
            )));
        }
        max_diag = max_diag.max(di);
    }

    if p == 1 {
        let w = sample_cov.to_owned_mat();
        let mut prec = Mat::<f64>::zeros(1, 1);
        prec[(0, 0)] = 1.0 / sample_cov[(0, 0)];
        return Ok(GraphicalLassoResult {
            covariance: w,
            precision: prec,
            alpha,
            dual_gap: 0.0,
            iterations: 0,
            converged: true,
        });
    }

    // Power-of-two covariance equilibration: S_tilde = S / s, alpha_tilde = alpha / s
    // keeps max_i S_tilde_{ii} in [1, 2) with 0-ULP mantissa loss so thresholds and
    // precision reconstruction are strictly scale-equivariant across [1e-150, 1e150].
    let scale = crate::utils::exact_pow2_scale(max_diag);
    let s_tilde = Mat::from_fn(p, p, |i, j| sample_cov[(i, j)] / scale);
    let alpha_tilde = alpha / scale;

    if alpha == 0.0 {
        let chol = CholeskySolver::factor(s_tilde.as_ref())?;
        let prec_tilde = chol.inverse()?;
        let mut prec = Mat::from_fn(p, p, |i, j| prec_tilde[(i, j)] / scale);
        symmetrize(&mut prec);
        return Ok(GraphicalLassoResult {
            covariance: sample_cov.to_owned_mat(),
            precision: prec,
            alpha: 0.0,
            dual_gap: 0.0,
            iterations: 1,
            converged: true,
        });
    }

    // Initialize W_tilde = diag(S_tilde) + soft-thresholded off-diagonals for SPD start
    let mut w_tilde = Mat::from_fn(p, p, |i, j| {
        if i == j {
            s_tilde[(i, i)]
        } else {
            soft_thresh(s_tilde[(i, j)], alpha_tilde)
        }
    });
    if CholeskySolver::factor(w_tilde.as_ref()).is_err() {
        w_tilde = Mat::from_fn(p, p, |i, j| if i == j { s_tilde[(i, i)] } else { 0.0 });
    }

    let pm1 = p - 1;
    // Warm-started regression coefficients beta^{(j)} of length p - 1 for each held-out column j
    let mut betas = vec![vec![0.0_f64; pm1]; p];
    let mut converged = false;
    let mut iterations = 0usize;

    let mut off_scale = 0.0_f64;
    let mut off_count = 0usize;
    for j in 0..p {
        for i in (j + 1)..p {
            off_scale += s_tilde[(i, j)].abs();
            off_count += 1;
        }
    }
    let avg_off = if off_count > 0 {
        (off_scale / (off_count as f64)).max(1.0)
    } else {
        1.0
    };
    let abs_tol = tol * avg_off;
    let inner_tol = (tol * 1e-3).min(1e-11);

    let mut others = Vec::with_capacity(pm1);
    let mut w11_beta = vec![0.0_f64; pm1];

    for iter in 0..max_iter {
        iterations = iter + 1;
        let mut max_w_diff = 0.0_f64;

        for j in 0..p {
            others.clear();
            for i in 0..p {
                if i != j {
                    others.push(i);
                }
            }

            let beta = &mut betas[j];
            // Precompute current w11 * beta
            for (k, &idx_k) in others.iter().enumerate() {
                let mut acc = 0.0_f64;
                for (l, &idx_l) in others.iter().enumerate() {
                    if beta[l] != 0.0 {
                        acc += w_tilde[(idx_k, idx_l)] * beta[l];
                    }
                }
                w11_beta[k] = acc;
            }

            // Inner coordinate descent on 0.5 * beta^T W11 beta - s12^T beta + alpha_tilde * ||beta||_1
            for _ in 0..500 {
                let mut inner_max = 0.0_f64;
                for (k, &idx_k) in others.iter().enumerate() {
                    let diag_k = w_tilde[(idx_k, idx_k)];
                    let old_bk = beta[k];
                    let r_k = s_tilde[(idx_k, j)] - (w11_beta[k] - diag_k * old_bk);
                    let new_bk = soft_thresh(r_k, alpha_tilde) / diag_k;
                    let delta = new_bk - old_bk;
                    if delta != 0.0 {
                        beta[k] = new_bk;
                        inner_max = inner_max.max(delta.abs());
                        for (l, &idx_l) in others.iter().enumerate() {
                            w11_beta[l] += w_tilde[(idx_l, idx_k)] * delta;
                        }
                    }
                }
                if inner_max <= inner_tol {
                    break;
                }
            }

            // Update column & row j of W_tilde: w12 = W11 * beta
            for (k, &idx_k) in others.iter().enumerate() {
                let new_val = w11_beta[k];
                let diff = (new_val - w_tilde[(idx_k, j)]).abs();
                if diff > max_w_diff {
                    max_w_diff = diff;
                }
                w_tilde[(idx_k, j)] = new_val;
                w_tilde[(j, idx_k)] = new_val;
            }
        }

        if max_w_diff <= abs_tol {
            converged = true;
            break;
        }
    }

    // Reconstruct sparse precision matrix Theta_tilde in O(1) scaled units
    let mut prec_tilde = Mat::<f64>::zeros(p, p);
    for (j, beta) in betas.iter().enumerate() {
        others.clear();
        for i in 0..p {
            if i != j {
                others.push(i);
            }
        }
        let mut dot_wb = 0.0_f64;
        for (k, &idx_k) in others.iter().enumerate() {
            dot_wb += w_tilde[(idx_k, j)] * beta[k];
        }
        let denom = (w_tilde[(j, j)] - dot_wb).max(1e-12);
        let theta_jj = 1.0 / denom;
        prec_tilde[(j, j)] = theta_jj;
        for (k, &idx_k) in others.iter().enumerate() {
            prec_tilde[(idx_k, j)] = -theta_jj * beta[k];
        }
    }
    symmetrize(&mut prec_tilde);
    // Clean exact near-zero symmetrization noise in dimensionless O(1) units
    for j in 0..p {
        for i in (j + 1)..p {
            if prec_tilde[(i, j)].abs() < 1e-12 {
                prec_tilde[(i, j)] = 0.0;
                prec_tilde[(j, i)] = 0.0;
            }
        }
    }

    // Exact scale-invariant duality gap: tr(S_tilde Theta_tilde) + alpha_tilde * ||Theta_tilde||_{1,off} - p
    let mut tr_st = 0.0_f64;
    let mut l1_off = 0.0_f64;
    for j in 0..p {
        for i in 0..p {
            tr_st += s_tilde[(i, j)] * prec_tilde[(i, j)];
            if i != j {
                l1_off += prec_tilde[(i, j)].abs();
            }
        }
    }
    let dual_gap = (tr_st + alpha_tilde * l1_off - (p as f64)).abs();

    // Unscale W = scale * W_tilde and Theta = Theta_tilde / scale
    let w = Mat::from_fn(p, p, |i, j| w_tilde[(i, j)] * scale);
    let precision = Mat::from_fn(p, p, |i, j| prec_tilde[(i, j)] / scale);

    Ok(GraphicalLassoResult {
        covariance: w,
        precision,
        alpha,
        dual_gap,
        iterations,
        converged,
    })
}
