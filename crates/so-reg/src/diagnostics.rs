//! Regression specification, heteroskedasticity, serial correlation, structural break,
//! likelihood ratio, and multivariate Delta-method inference diagnostics.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, WeightKind, validate_finite_slice,
    validate_non_empty, validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, accurate_mean_and_residuals, col_ref_from_slice, col_to_vec,
    inf_norm, l2_norm, mat_mul, mat_mul_t, mat_vec_mul, validate_finite_mat,
};

use crate::linear::LinearFit;
use crate::utils::{
    factor_equilibrated_qr_mat, has_constant_column, normal_inference, serde_mat,
    std_errors_from_vcov, symmetrize, validate_xy,
};

/// Dual Lagrange-Multiplier ($\chi^2$) and finite-sample $F$ diagnostic test output
/// returned by [`breusch_pagan_test`], [`white_test`], and [`breusch_godfrey_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmFTestResult {
    /// Asymptotic Lagrange Multiplier ($\chi^2$) test result.
    pub lm: HypothesisTest,
    /// Finite-sample $F$-statistic test result.
    pub f_test: HypothesisTest,
}

/// Core auxiliary-regression LM & F-test helper (used by Breusch–Pagan and White tests).
fn auxiliary_lm_f_test(
    z: MatRef<'_, f64>,
    target: &[f64],
    lm_name: &str,
    f_name: &str,
) -> SoResult<LmFTestResult> {
    let n = z.nrows();
    let (qr, _, _, z_eq) = factor_equilibrated_qr_mat(z, n)?;
    let rank = qr.rank();
    let has_const = has_constant_column(z);
    let q = if has_const {
        rank.saturating_sub(1)
    } else {
        rank
    };
    if q == 0 {
        return Err(SoError::InvalidInput(format!(
            "{lm_name}: auxiliary design matrix has no non-constant regressors"
        )));
    }
    if n <= rank {
        return Err(SoError::InsufficientObservations {
            context: lm_name.to_owned(),
            required: rank + 1,
            actual: n,
        });
    }

    // Power-of-two scale target so RSS/TSS are immune to overflow/underflow at extreme scales.
    let max_t = inf_norm(target);
    let t_scale = if max_t > 0.0 && max_t.is_finite() {
        so_linalg::exact_pow2_scale(max_t)
    } else {
        1.0
    };
    let target_s: Vec<f64> = target.iter().map(|&v| v / t_scale).collect();

    let beta_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(&target_s))?.as_ref());
    let fitted = mat_vec_mul(z_eq.as_ref(), &beta_eq)?;
    let rss: f64 = target_s
        .iter()
        .zip(fitted.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let nf = n as f64;
    let tss: f64 = if has_const {
        let parts = accurate_mean_and_residuals(&target_s)?;
        parts.residuals.iter().map(|&r| r * r).sum()
    } else {
        target_s.iter().map(|&yi| yi * yi).sum()
    };

    let r2 = if tss > 0.0 {
        (1.0_f64 - rss / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let qf = q as f64;
    let df_resid = nf - (rank as f64);
    let lm_stat = nf * r2;
    let lm_p = ChiSquared::new(qf)?.sf(lm_stat).clamp(0.0, 1.0);

    let f_stat = if 1.0 - r2 > 1e-15 {
        (r2 / qf) / ((1.0 - r2) / df_resid)
    } else if r2 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let f_p = FisherF::new(qf, df_resid)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(LmFTestResult {
        lm: HypothesisTest {
            test_name: lm_name.to_owned(),
            statistic: lm_stat,
            p_value: lm_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
        f_test: HypothesisTest {
            test_name: f_name.to_owned(),
            statistic: f_stat,
            p_value: f_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
    })
}

/// Breusch–Pagan / Koenker (1981) studentized heteroskedasticity test (both LM $\chi^2$ and $F$).
///
/// Regresses squared residuals $e_i^2$ on `x` (which should normally include a constant column).
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid or `x` lacks non-constant columns or degrees of freedom.
pub fn breusch_pagan_test(x: MatRef<'_, f64>, resid: &[f64]) -> SoResult<LmFTestResult> {
    let _ = validate_xy("breusch_pagan_test", x, resid)?;
    let e2: Vec<f64> = resid.iter().map(|&r| r * r).collect();
    auxiliary_lm_f_test(x, &e2, "Breusch-Pagan LM test", "Breusch-Pagan F-test")
}

/// White (1980) general heteroskedasticity test (both LM $\chi^2$ and $F$).
///
/// Automatically augments `x` with squares and pairwise cross-products of all non-constant
/// predictors, handling any collinearity cleanly via column-pivoted QR.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid or insufficient observations exist for the expanded basis.
pub fn white_test(x: MatRef<'_, f64>, resid: &[f64]) -> SoResult<LmFTestResult> {
    let (n, p) = validate_xy("white_test", x, resid)?;

    // Center and standardize non-constant predictors before forming squares and cross-products:
    // the column space of [1, X, X \odot X] is affine-invariant while preventing x^2 overflow
    // and kappa^2 amplification across extreme predictor scales.
    let nf = n as f64;
    let mut std_cols: Vec<Vec<f64>> = Vec::new();
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..p {
        let first = x[(0, j)];
        let mut varies = false;
        for i in 1..n {
            if x[(i, j)] != first {
                varies = true;
                break;
            }
        }
        if !varies {
            continue;
        }
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = x[(i, j)];
        }
        let parts = accurate_mean_and_residuals(&col_buf)?;
        let sd = l2_norm(&parts.residuals) / nf.sqrt();
        if sd > 0.0 && sd.is_finite() {
            std_cols.push(parts.residuals.into_iter().map(|r| r / sd).collect());
        }
    }
    if std_cols.is_empty() {
        return Err(SoError::InvalidInput(
            "white_test requires at least one non-constant predictor column".to_owned(),
        ));
    }

    let k = std_cols.len();
    let total_cols = 1 + k + k * (k + 1) / 2;
    let mut aux = Mat::<f64>::zeros(n, total_cols);
    for i in 0..n {
        aux[(i, 0)] = 1.0;
        let mut col = 1usize;
        for zcol in &std_cols {
            aux[(i, col)] = zcol[i];
            col += 1;
        }
        for a in 0..k {
            let za = std_cols[a][i];
            for zcol_b in &std_cols[a..] {
                aux[(i, col)] = za * zcol_b[i];
                col += 1;
            }
        }
    }

    let e2: Vec<f64> = resid.iter().map(|&r| r * r).collect();
    auxiliary_lm_f_test(
        aux.as_ref(),
        &e2,
        "White heteroskedasticity LM test",
        "White heteroskedasticity F-test",
    )
}

/// Goldfeld–Quandt (1965) two-regime variance-ratio $F$-test for heteroskedasticity.
///
/// Splits observations at `split_frac` $\in (0, 1)$ into `0..split_idx` and `split_idx..n`,
/// fits OLS on each subsample via `ColPivQrSolver`, and tests $H_0: \sigma_2^2 = \sigma_1^2$
/// against $H_1: \sigma_2^2 > \sigma_1^2$.
///
/// # Errors
///
/// Returns [`SoError`] if `split_frac` is outside `(0, 1)` or either subsample lacks degrees of freedom.
pub fn goldfeld_quandt_test(
    x: MatRef<'_, f64>,
    y: &[f64],
    split_frac: f64,
) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("goldfeld_quandt_test", x, y)?;
    if !split_frac.is_finite() || split_frac <= 0.0 || split_frac >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "goldfeld_quandt_test requires split_frac in (0, 1), got {split_frac}"
        )));
    }
    let split_idx = ((n as f64) * split_frac).round() as usize;
    let n1 = split_idx;
    let n2 = n.saturating_sub(split_idx);
    if n1 <= p || n2 <= p {
        return Err(SoError::InsufficientObservations {
            context: "goldfeld_quandt_test subsamples".to_owned(),
            required: p + 1,
            actual: n1.min(n2),
        });
    }

    let x1 = x.subrows(0, n1).map_err(so_linalg::map_error)?;
    let x2 = x.subrows(split_idx, n2).map_err(so_linalg::map_error)?;

    let qr1 = ColPivQrSolver::factor(x1, None)?;
    let qr2 = ColPivQrSolver::factor(x2, None)?;
    let df1 = (n1 as f64) - (qr1.rank() as f64);
    let df2 = (n2 as f64) - (qr2.rank() as f64);
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "goldfeld_quandt_test subsample df".to_owned(),
            required: p + 1,
            actual: n1.min(n2),
        });
    }

    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(&y[..split_idx]))?.as_ref());
    let b2 = col_to_vec(qr2.solve_ls(col_ref_from_slice(&y[split_idx..]))?.as_ref());
    let fit1 = mat_vec_mul(x1, &b1)?;
    let fit2 = mat_vec_mul(x2, &b2)?;

    let rss1: f64 = y[..split_idx]
        .iter()
        .zip(fit1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss2: f64 = y[split_idx..]
        .iter()
        .zip(fit2.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let s1 = rss1 / df1;
    let s2 = rss2 / df2;
    let f_stat = if s1 > 0.0 {
        s2 / s1
    } else if s2 > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };
    let p_val = FisherF::new(df2, df1)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Goldfeld-Quandt F-test".to_owned(),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df2),
        alternative: Alternative::Greater,
        estimate: Some(f_stat),
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// Exact Durbin–Watson (1950) first-order autocorrelation test statistic
/// $DW = \frac{\sum_{t=1}^{n-1} (e_t - e_{t-1})^2}{\sum_{t=0}^{n-1} e_t^2} \in [0, 4]$.
///
/// # Errors
///
/// Returns [`SoError`] if `resid` has fewer than 2 observations, contains non-finite values,
/// or has zero total squared norm.
pub fn durbin_watson(resid: &[f64]) -> SoResult<f64> {
    validate_non_empty("durbin_watson", resid)?;
    if resid.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "durbin_watson".to_owned(),
            required: 2,
            actual: resid.len(),
        });
    }
    validate_finite_slice("resid", resid)?;
    let r_norm = l2_norm(resid);
    if r_norm <= 0.0 {
        return Err(SoError::NumericalInstability(
            "durbin_watson: residual sum of squares is zero".to_owned(),
        ));
    }
    let diffs: Vec<f64> = resid.windows(2).map(|w| w[1] - w[0]).collect();
    let ratio = l2_norm(&diffs) / r_norm;
    Ok(ratio * ratio)
}

/// Breusch–Godfrey (1978) Lagrange Multiplier and $F$-test for AR(`nlags`) serial correlation.
///
/// Regresses residuals $e_t$ on $[X, e_{t-1}, \dots, e_{t-\text{nlags}}]$ with zero-padded
/// pre-sample lags (matching Godfrey 1978 and `statsmodels.acorr_breusch_godfrey`).
///
/// # Errors
///
/// Returns [`SoError`] if `nlags == 0`, inputs are invalid, or insufficient degrees of freedom exist.
pub fn breusch_godfrey_test(
    x: MatRef<'_, f64>,
    resid: &[f64],
    nlags: usize,
) -> SoResult<LmFTestResult> {
    let (n, p) = validate_xy("breusch_godfrey_test", x, resid)?;
    if nlags == 0 {
        return Err(SoError::InvalidInput(
            "breusch_godfrey_test requires nlags >= 1".to_owned(),
        ));
    }
    if n <= p + nlags {
        return Err(SoError::InsufficientObservations {
            context: "breusch_godfrey_test".to_owned(),
            required: p + nlags + 1,
            actual: n,
        });
    }

    let aux = Mat::from_fn(n, p + nlags, |t, j| {
        if j < p {
            x[(t, j)]
        } else {
            let lag = j - p + 1;
            if t >= lag { resid[t - lag] } else { 0.0 }
        }
    });

    let (qr0, _, _, x_eq) = factor_equilibrated_qr_mat(x, n)?;
    let (qr1, _, _, aux_eq) = factor_equilibrated_qr_mat(aux.as_ref(), n)?;
    let rank1 = qr1.rank();
    let df_resid = (n as f64) - (rank1 as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "breusch_godfrey_test auxiliary df".to_owned(),
            required: rank1 + 1,
            actual: n,
        });
    }

    let max_e = inf_norm(resid);
    let e_scale = if max_e > 0.0 && max_e.is_finite() {
        so_linalg::exact_pow2_scale(max_e)
    } else {
        1.0
    };
    let resid_s: Vec<f64> = resid.iter().map(|&e| e / e_scale).collect();

    let b0 = col_to_vec(qr0.solve_ls(col_ref_from_slice(&resid_s))?.as_ref());
    let fit0 = mat_vec_mul(x_eq.as_ref(), &b0)?;
    let rss0: f64 = resid_s
        .iter()
        .zip(fit0.iter())
        .map(|(&e, &f)| (e - f).powi(2))
        .sum();

    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(&resid_s))?.as_ref());
    let fit1 = mat_vec_mul(aux_eq.as_ref(), &b1)?;
    let rss1: f64 = resid_s
        .iter()
        .zip(fit1.iter())
        .map(|(&e, &f)| (e - f).powi(2))
        .sum();

    let tss: f64 = resid_s.iter().map(|&e| e * e).sum();
    let r2 = if tss > 0.0 {
        (1.0 - rss1 / tss).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let qf = nlags as f64;
    let nf = n as f64;
    let lm_stat = nf * r2;
    let lm_p = ChiSquared::new(qf)?.sf(lm_stat).clamp(0.0, 1.0);

    let f_stat = if rss1 > 0.0 {
        ((rss0 - rss1).max(0.0) / qf) / (rss1 / df_resid)
    } else if rss0 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let f_p = FisherF::new(qf, df_resid)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(LmFTestResult {
        lm: HypothesisTest {
            test_name: format!("Breusch-Godfrey LM test (lags={nlags})"),
            statistic: lm_stat,
            p_value: lm_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
        f_test: HypothesisTest {
            test_name: format!("Breusch-Godfrey F-test (lags={nlags})"),
            statistic: f_stat,
            p_value: f_p,
            df: Some(qf),
            alternative: Alternative::Greater,
            estimate: Some(r2),
            null_value: Some(0.0),
            conf_int: None,
        },
    })
}

/// Ramsey (1969) RESET functional-form misspecification $F$-test.
///
/// Augments `x` with normalized powers $\hat{y}^2, \dots, \hat{y}^{\text{max\_power}}$
/// of the baseline OLS fitted values and tests their joint exclusion via an exact nested $F$-test.
///
/// # Errors
///
/// Returns [`SoError`] if `max_power < 2`, inputs are invalid, or augmented design has no extra rank.
pub fn ramsey_reset_test(
    x: MatRef<'_, f64>,
    y: &[f64],
    max_power: usize,
) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("ramsey_reset_test", x, y)?;
    if max_power < 2 {
        return Err(SoError::InvalidInput(format!(
            "ramsey_reset_test requires max_power >= 2, got {max_power}"
        )));
    }
    let n_powers = max_power - 1;
    if n <= p + n_powers {
        return Err(SoError::InsufficientObservations {
            context: "ramsey_reset_test".to_owned(),
            required: p + n_powers + 1,
            actual: n,
        });
    }

    let (qr0, _, _, x_eq) = factor_equilibrated_qr_mat(x, n)?;
    let rank0 = qr0.rank();
    let max_y = inf_norm(y);
    let y_scale = if max_y > 0.0 && max_y.is_finite() {
        so_linalg::exact_pow2_scale(max_y)
    } else {
        1.0
    };
    let y_s: Vec<f64> = y.iter().map(|&v| v / y_scale).collect();
    let beta0_eq = col_to_vec(qr0.solve_ls(col_ref_from_slice(&y_s))?.as_ref());
    let yhat = mat_vec_mul(x_eq.as_ref(), &beta0_eq)?;
    let rss0: f64 = y_s
        .iter()
        .zip(yhat.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    // Standardize fitted values to zero mean and unit SD before forming powers (F-test is affine-invariant).
    let yhat_parts = accurate_mean_and_residuals(&yhat)?;
    let max_abs_yhat = inf_norm(&yhat);
    let sd_yhat = l2_norm(&yhat_parts.residuals) / (n as f64).sqrt();
    if !sd_yhat.is_finite() || sd_yhat <= 64.0 * f64::EPSILON * max_abs_yhat || sd_yhat == 0.0 {
        return Err(SoError::SingularMatrix(
            "ramsey_reset_test: fitted values are numerically constant".to_owned(),
        ));
    }
    let z_yhat: Vec<f64> = yhat_parts.residuals.iter().map(|&r| r / sd_yhat).collect();

    let x_aug = Mat::from_fn(n, p + n_powers, |i, j| {
        if j < p {
            x_eq[(i, j)]
        } else {
            let pow = (j - p + 2) as i32;
            z_yhat[i].powi(pow)
        }
    });
    let (qr1, _, _, x_aug_eq) = factor_equilibrated_qr_mat(x_aug.as_ref(), n)?;
    let rank1 = qr1.rank();
    let df1 = rank1.saturating_sub(rank0);
    if df1 == 0 {
        return Err(SoError::SingularMatrix(
            "ramsey_reset_test: fitted-value powers are collinear with X".to_owned(),
        ));
    }
    let df2 = (n as f64) - (rank1 as f64);
    if df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "ramsey_reset_test augmented model".to_owned(),
            required: rank1 + 1,
            actual: n,
        });
    }

    let beta1_eq = col_to_vec(qr1.solve_ls(col_ref_from_slice(&y_s))?.as_ref());
    let yhat1 = mat_vec_mul(x_aug_eq.as_ref(), &beta1_eq)?;
    let rss1: f64 = y_s
        .iter()
        .zip(yhat1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let df1_f = df1 as f64;
    let f_stat = if rss1 > 0.0 {
        ((rss0 - rss1).max(0.0) / df1_f) / (rss1 / df2)
    } else if rss0 > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_val = FisherF::new(df1_f, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: format!("Ramsey RESET test (max_power={max_power})"),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df1_f),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Chow (1960) structural break $F$-test comparing a pooled OLS regression against separate
/// regressions on `0..split_idx` and `split_idx..n`.
///
/// # Errors
///
/// Returns [`SoError`] if `split_idx` leaves either regime with $\le p$ observations.
pub fn chow_test(x: MatRef<'_, f64>, y: &[f64], split_idx: usize) -> SoResult<HypothesisTest> {
    let (n, p) = validate_xy("chow_test", x, y)?;
    if split_idx <= p || n.saturating_sub(split_idx) <= p {
        return Err(SoError::InsufficientObservations {
            context: "chow_test regime sizes".to_owned(),
            required: p + 1,
            actual: split_idx.min(n.saturating_sub(split_idx)),
        });
    }

    let qr_pool = ColPivQrSolver::factor(x, None)?;
    let k = qr_pool.rank();
    let b_pool = col_to_vec(qr_pool.solve_ls(col_ref_from_slice(y))?.as_ref());
    let fit_pool = mat_vec_mul(x, &b_pool)?;
    let rss_pool: f64 = y
        .iter()
        .zip(fit_pool.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();

    let n1 = split_idx;
    let n2 = n - split_idx;
    let x1 = x.subrows(0, n1).map_err(so_linalg::map_error)?;
    let x2 = x.subrows(split_idx, n2).map_err(so_linalg::map_error)?;

    let qr1 = ColPivQrSolver::factor(x1, None)?;
    let qr2 = ColPivQrSolver::factor(x2, None)?;
    let b1 = col_to_vec(qr1.solve_ls(col_ref_from_slice(&y[..split_idx]))?.as_ref());
    let b2 = col_to_vec(qr2.solve_ls(col_ref_from_slice(&y[split_idx..]))?.as_ref());
    let fit1 = mat_vec_mul(x1, &b1)?;
    let fit2 = mat_vec_mul(x2, &b2)?;

    let rss1: f64 = y[..split_idx]
        .iter()
        .zip(fit1.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss2: f64 = y[split_idx..]
        .iter()
        .zip(fit2.iter())
        .map(|(&yi, &fi)| (yi - fi).powi(2))
        .sum();
    let rss_unres = rss1 + rss2;

    let df1 = k as f64;
    let df2 = (n as f64) - 2.0 * (k as f64);
    if df1 <= 0.0 || df2 <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "chow_test residual degrees of freedom".to_owned(),
            required: 2 * k + 1,
            actual: n,
        });
    }

    let f_stat = if rss_unres > 0.0 {
        ((rss_pool - rss_unres).max(0.0) / df1) / (rss_unres / df2)
    } else if rss_pool > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let p_val = FisherF::new(df1, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Chow structural break F-test".to_owned(),
        statistic: f_stat,
        p_value: p_val,
        df: Some(df1),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Likelihood Ratio $\chi^2$ test $LR = 2 (\ell_{\text{unrestricted}} - \ell_{\text{restricted}}) \sim \chi^2_{\text{df}}$.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are non-finite, `df <= 0`, or `ll_unrestricted < ll_restricted - 1e-6`.
pub fn likelihood_ratio_test(
    ll_unrestricted: f64,
    ll_restricted: f64,
    df: f64,
) -> SoResult<HypothesisTest> {
    if !ll_unrestricted.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ll_unrestricted".to_owned(),
            index: 0,
        });
    }
    if !ll_restricted.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "ll_restricted".to_owned(),
            index: 0,
        });
    }
    validate_positive("df", df)?;
    let diff = ll_unrestricted - ll_restricted;
    if diff < -1e-6 {
        return Err(SoError::InvalidInput(format!(
            "likelihood_ratio_test: unrestricted log-likelihood ({ll_unrestricted}) is below restricted ({ll_restricted})"
        )));
    }
    let lr = (2.0 * diff).max(0.0);
    let p_val = ChiSquared::new(df)?.sf(lr).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Likelihood Ratio chi-squared test".to_owned(),
        statistic: lr,
        p_value: p_val,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: Some(diff.max(0.0)),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Result of multivariate Delta-method nonlinear parameter inference for $g(\theta) \in \mathbb{R}^m$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaMethodResult {
    /// Point estimates $\hat{g} = g(\hat{\theta}) \in \mathbb{R}^m$.
    pub estimates: Vec<f64>,
    /// Asymptotic covariance matrix $J(\hat{\theta}) \hat{V} J(\hat{\theta})^\top \in \mathbb{R}^{m \times m}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Delta-method standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values.
    pub p_values: Vec<f64>,
    /// Asymptotic `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
}

/// Multivariate Delta-method asymptotic inference for a smooth transformation
/// $g: \mathbb{R}^p \to \mathbb{R}^m$ with Jacobian $J(\theta) = \frac{\partial g}{\partial \theta} \in \mathbb{R}^{m \times p}$.
///
/// Computes $\widehat{\operatorname{Cov}}(g(\hat{\theta})) = J(\hat{\theta}) \hat{V} J(\hat{\theta})^\top$,
/// standard errors, $z$-statistics, two-sided $p$-values, and $(1 - \alpha)$ confidence intervals.
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, inputs or outputs are non-finite, or `alpha` is outside `(0, 1)`.
pub fn delta_method<G, J>(
    params: &[f64],
    vcov: MatRef<'_, f64>,
    g_fn: G,
    grad_fn: J,
    alpha: f64,
) -> SoResult<DeltaMethodResult>
where
    G: Fn(&[f64]) -> SoResult<Vec<f64>>,
    J: Fn(&[f64]) -> SoResult<Mat<f64>>,
{
    let p = params.len();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "delta_method: params must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("params", params)?;
    if vcov.nrows() != p || vcov.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "delta_method vcov".to_owned(),
            expected: p,
            actual: if vcov.nrows() != p {
                vcov.nrows()
            } else {
                vcov.ncols()
            },
        });
    }
    validate_finite_mat("vcov", vcov)?;

    let estimates = g_fn(params)?;
    let m = estimates.len();
    if m == 0 {
        return Err(SoError::InvalidInput(
            "delta_method: g_fn returned empty vector".to_owned(),
        ));
    }
    validate_finite_slice("g(params)", &estimates)?;

    let jac = grad_fn(params)?;
    if jac.nrows() != m || jac.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "delta_method Jacobian dimensions".to_owned(),
            expected: m * p,
            actual: jac.nrows() * jac.ncols(),
        });
    }
    validate_finite_mat("jacobian", jac.as_ref())?;

    let jv = mat_mul(jac.as_ref(), vcov)?;
    let mut g_vcov = mat_mul_t(jv.as_ref(), jac.as_ref())?;
    symmetrize(&mut g_vcov)?;

    let std_errors = std_errors_from_vcov(g_vcov.as_ref());
    let (z_values, p_values, conf_int) = normal_inference(&estimates, &std_errors, alpha)?;

    Ok(DeltaMethodResult {
        estimates,
        vcov: g_vcov,
        std_errors,
        z_values,
        p_values,
        conf_int,
    })
}

/// Internally studentized (standardized) residuals
/// $r_i = \frac{e_{\text{eff}, i}}{\hat{\sigma}\sqrt{1 - h_{ii}}}$
/// (matching `statsmodels` `OLSInfluence.resid_studentized_internal` and R `rstandard`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `fit` has inconsistent internal vector lengths.
pub fn internally_studentized_residuals(fit: &LinearFit) -> SoResult<Vec<f64>> {
    let n = fit.n_obs;
    if fit.residuals.len() != n || fit.hat_diag.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "internally_studentized_residuals fit vectors".to_owned(),
            expected: n,
            actual: fit.residuals.len().min(fit.hat_diag.len()),
        });
    }
    let sigma = fit.sigma_equilibrated();
    let weights = fit.weights();
    let is_freq = fit.weight_kind == WeightKind::Frequency;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hi = fit.hat_diag[i];
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 || sigma <= 0.0 || !sigma.is_finite() {
            out.push(0.0);
        } else {
            let e_eff = match weights {
                Some(w) if w[i] <= 0.0 => 0.0,
                Some(_) if is_freq => fit.residuals[i],
                Some(w) => w[i].max(0.0).sqrt() * fit.residuals[i],
                None => fit.residuals[i],
            };
            out.push(e_eff / (sigma * om_h.sqrt()));
        }
    }
    Ok(out)
}

/// Exact Belsley–Kuh–Welsch (1980) `DFBETAS` parameter influence matrix ($n \times p$)
/// measuring the standardized shift in $\hat{\beta}_j$ when observation $i$ is deleted
/// (matching `statsmodels` `OLSInfluence.dfbetas` and R `dfbetas`).
///
/// Computed in closed form in $O(n p^2)$ via the Sherman–Morrison rank-1 leave-one-out
/// identity without refitting $n$ times:
///
/// $$\operatorname{DFBETAS}_{i,j} = \frac{e_{\text{eff}, i}\, (A B)_{i, j}}{(1 - h_{ii})\, s_{(-i)} \sqrt{B_{jj}}}$$
///
/// where $B = (A^\top A)^+$ and $s_{(-i)}$ is the leave-one-out residual standard error.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x` shape does not match `fit`,
/// [`SoError::NonFiniteInput`] on non-finite entries, or
/// [`SoError::InsufficientObservations`] if `fit.df_resid <= 1.0`.
pub fn dfbetas(x: MatRef<'_, f64>, fit: &LinearFit) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    if n != fit.n_obs || p != fit.coefficients.len() {
        return Err(SoError::DimensionMismatch {
            context: "dfbetas design matrix".to_owned(),
            expected: fit.n_obs * fit.coefficients.len(),
            actual: n * p,
        });
    }
    validate_finite_mat("x", x)?;
    if !fit.df_resid.is_finite() || fit.df_resid <= 1.0 {
        return Err(SoError::InsufficientObservations {
            context: "dfbetas requires df_resid > 1".to_owned(),
            required: fit.rank + 2,
            actual: n,
        });
    }

    let bread = fit.xtx_pinv();
    let weights = fit.weights();
    let is_freq = fit.weight_kind == WeightKind::Frequency;
    let rss_eq = fit.rss_equilibrated();
    let a_eff_storage = weights.map(|w| {
        Mat::from_fn(n, p, |i, j| {
            if w[i] <= 0.0 {
                0.0
            } else if is_freq {
                x[(i, j)]
            } else {
                w[i].sqrt() * x[(i, j)]
            }
        })
    });
    let a_eff = a_eff_storage.as_ref().map_or(x, Mat::as_ref);
    let c_mat = mat_mul(a_eff, bread)?;

    let diag_sqrt: Vec<f64> = (0..p).map(|j| bread[(j, j)].max(0.0).sqrt()).collect();
    let mut out = Mat::<f64>::zeros(n, p);

    for i in 0..n {
        let hi = fit.hat_diag[i];
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 {
            continue;
        }
        let e_eff = match weights {
            Some(w) if w[i] <= 0.0 => continue,
            Some(_) if is_freq => fit.residuals[i],
            Some(w) => w[i].max(0.0).sqrt() * fit.residuals[i],
            None => fit.residuals[i],
        };
        let rss_del = (rss_eq - e_eff * e_eff / om_h).max(0.0);
        let s_del = (rss_del / (fit.df_resid - 1.0)).sqrt();
        if s_del <= 0.0 || !s_del.is_finite() {
            continue;
        }
        let denom_i = om_h * s_del;
        for (j, &dj) in diag_sqrt.iter().enumerate() {
            if dj > 0.0 {
                out[(i, j)] = (e_eff * c_mat[(i, j)]) / (denom_i * dj);
            }
        }
    }
    Ok(out)
}

/// Exact Belsley–Kuh–Welsch (1980) `COVRATIO` determinant ratio measuring the effect of
/// deleting observation $i$ on $\det(\widehat{\operatorname{Cov}}(\hat{\beta}))$
/// (matching `statsmodels` `OLSInfluence.cov_ratio` and R `covratio`):
///
/// $$\operatorname{COVRATIO}_i = \left(\frac{s_{(-i)}^2}{\hat{\sigma}^2}\right)^{r} \frac{1}{1 - h_{ii}}$$
///
/// where $r = \operatorname{rank}(X)$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `fit.df_resid <= 1.0`, or
/// [`SoError::InvalidInput`] if `fit.sigma <= 0.0`.
pub fn covratio(fit: &LinearFit) -> SoResult<Vec<f64>> {
    let n = fit.n_obs;
    if !fit.df_resid.is_finite() || fit.df_resid <= 1.0 {
        return Err(SoError::InsufficientObservations {
            context: "covratio requires df_resid > 1".to_owned(),
            required: fit.rank + 2,
            actual: n,
        });
    }
    let sigma_eq = fit.sigma_equilibrated();
    let sigma2 = sigma_eq * sigma_eq;
    if sigma2 <= 0.0 || !sigma2.is_finite() {
        return Err(SoError::InvalidInput(
            "covratio is undefined when residual variance is zero".to_owned(),
        ));
    }

    let weights = fit.weights();
    let is_freq = fit.weight_kind == WeightKind::Frequency;
    let rss_eq = fit.rss_equilibrated();
    let r_exp = fit.rank as i32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hi = fit.hat_diag[i];
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 {
            out.push(f64::INFINITY);
            continue;
        }
        let e_eff = match weights {
            Some(w) if w[i] <= 0.0 => {
                out.push(1.0);
                continue;
            }
            Some(_) if is_freq => fit.residuals[i],
            Some(w) => w[i].max(0.0).sqrt() * fit.residuals[i],
            None => fit.residuals[i],
        };
        let rss_del = (rss_eq - e_eff * e_eff / om_h).max(0.0);
        let s_del2 = rss_del / (fit.df_resid - 1.0);
        out.push((s_del2 / sigma2).powi(r_exp) / om_h);
    }
    Ok(out)
}

/// Single model row in a nested linear-model ANOVA table returned by [`anova_lm_nested`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnovaLmRow {
    /// Residual degrees of freedom of this model.
    pub df_resid: f64,
    /// Residual sum of squares (RSS / SSR) of this model.
    pub ssr: f64,
    /// Increase in model degrees of freedom relative to the previous restricted model (`None` for row 0).
    pub df_diff: Option<f64>,
    /// Reduction in residual sum of squares `ssr[i - 1] - ssr[i]` (`None` for row 0).
    pub ss_diff: Option<f64>,
    /// Sequential nested $F$-statistic `(ss_diff / df_diff) / scale` (`None` for row 0).
    pub f_statistic: Option<f64>,
    /// Upper-tail $F$-test $p$-value `Pr(>F)` (`None` for row 0).
    pub p_value: Option<f64>,
}

/// Sequential nested-model ANOVA comparison table returned by [`anova_lm_nested`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnovaLmResult {
    /// Ordered model rows from most restricted to largest (full) model.
    pub rows: Vec<AnovaLmRow>,
    /// Reference residual mean square $\hat{\sigma}_{\text{full}}^2 = \mathrm{SSR}_{\text{full}} / \mathrm{df}_{\text{full}}$
    /// from the largest model.
    pub scale: f64,
    /// Denominator residual degrees of freedom from the largest model.
    pub scale_df: f64,
}

/// Sequential Analysis of Variance ($F$-test) table comparing a sequence of nested linear
/// models ordered from most restricted to most general
/// (matching `statsmodels.stats.anova.anova_lm` and R `anova(m1, m2, ...)`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if fewer than 2 models are supplied,
/// [`SoError::DimensionMismatch`] if models were fit on different observation counts, or
/// [`SoError::InvalidInput`] if models are not ordered with strictly decreasing `df_resid`
/// or the largest model has non-positive residual degrees of freedom.
pub fn anova_lm_nested(fits: &[&LinearFit]) -> SoResult<AnovaLmResult> {
    if fits.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "anova_lm_nested models".to_owned(),
            required: 2,
            actual: fits.len(),
        });
    }
    let n_obs = fits[0].n_obs;
    let n_active0 = if fits[0].n_active > 0 {
        fits[0].n_active
    } else {
        n_obs
    };
    let n_eff0 = if fits[0].n_eff > 0.0 {
        fits[0].n_eff
    } else {
        n_obs as f64
    };
    let wk0 = fits[0].weight_kind;
    if wk0 == WeightKind::Sampling {
        return Err(SoError::InvalidInput(
            "anova_lm_nested does not support WeightKind::Sampling (pweight): classical RSS-ratio F-test is invalid under complex survey weights"
                .to_owned(),
        ));
    }

    let norm_weights = |fit: &LinearFit| -> SoResult<(f64, Option<Vec<f64>>)> {
        if let Some(w) = fit.weights() {
            let s: f64 = w.iter().copied().filter(|&v| v > 0.0).sum();
            if !s.is_finite() || s <= 0.0 {
                return Err(SoError::InvalidInput(
                    "anova_lm_nested: model weights must have strictly positive finite sum"
                        .to_owned(),
                ));
            }
            let nw: Vec<f64> = w
                .iter()
                .map(|&v| if v > 0.0 { v / s } else { 0.0 })
                .collect();
            Ok((s, Some(nw)))
        } else {
            Ok((fit.n_obs as f64, None))
        }
    };

    let (w_sum0, nw0) = norm_weights(fits[0])?;
    let mut rss_norm = Vec::with_capacity(fits.len());
    rss_norm.push(fits[0].rss_equilibrated() / w_sum0);

    for (idx, fit) in fits.iter().enumerate().skip(1) {
        if fit.weight_kind == WeightKind::Sampling {
            return Err(SoError::InvalidInput(
                "anova_lm_nested does not support WeightKind::Sampling (pweight): classical RSS-ratio F-test is invalid under complex survey weights"
                    .to_owned(),
            ));
        }
        if fit.n_obs != n_obs {
            return Err(SoError::DimensionMismatch {
                context: format!("anova_lm_nested model[{idx}] n_obs"),
                expected: n_obs,
                actual: fit.n_obs,
            });
        }
        let n_active_i = if fit.n_active > 0 {
            fit.n_active
        } else {
            fit.n_obs
        };
        let n_eff_i = if fit.n_eff > 0.0 {
            fit.n_eff
        } else {
            fit.n_obs as f64
        };
        if fit.weight_kind != wk0 || n_active_i != n_active0 || (n_eff_i - n_eff0).abs() > 1e-9 {
            return Err(SoError::InvalidInput(format!(
                "anova_lm_nested requires matching weight_kind, n_active, and n_eff across nested models; model[0]=({wk0:?}, n_active={n_active0}, n_eff={n_eff0}) vs model[{idx}]=({:?}, n_active={n_active_i}, n_eff={n_eff_i})",
                fit.weight_kind
            )));
        }
        let (w_sum_i, nw_i) = norm_weights(fit)?;
        match (wk0, fits[0].weights(), fit.weights()) {
            (WeightKind::Frequency, Some(w0), Some(wi)) => {
                if w0.len() != wi.len()
                    || w0
                        .iter()
                        .zip(wi.iter())
                        .any(|(&a, &b)| (a - b).abs() > 1e-12)
                {
                    return Err(SoError::InvalidInput(format!(
                        "anova_lm_nested model[{idx}] frequency weights do not match model[0]"
                    )));
                }
            }
            (WeightKind::Analytic, Some(_), Some(_)) => {
                if let (Some(a), Some(b)) = (&nw0, &nw_i)
                    && (a.len() != b.len()
                        || a.iter().zip(b.iter()).any(|(&x, &y)| {
                            (x == 0.0) != (y == 0.0)
                                || (x - y).abs() > 1e-10 * x.abs().max(y.abs()).max(1e-12)
                        }))
                {
                    return Err(SoError::InvalidInput(format!(
                        "anova_lm_nested model[{idx}] analytic weights are not proportional to model[0]"
                    )));
                }
            }
            _ => {}
        }
        if fit.df_resid >= fits[idx - 1].df_resid {
            return Err(SoError::InvalidInput(format!(
                "anova_lm_nested requires models ordered by increasing complexity (strictly decreasing df_resid); model[{idx}] has df_resid={} >= previous {}",
                fit.df_resid,
                fits[idx - 1].df_resid
            )));
        }
        rss_norm.push(fit.rss_equilibrated() / w_sum_i);
    }

    let largest = fits[fits.len() - 1];
    if !largest.df_resid.is_finite() || largest.df_resid <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "anova_lm_nested: largest model must have positive df_resid, got {}",
            largest.df_resid
        )));
    }
    let scale_df = largest.df_resid;
    let scale_norm = rss_norm[fits.len() - 1] / scale_df;
    let raw_scale0 = w_sum0 * fits[0].weight_scale();

    let mut rows = Vec::with_capacity(fits.len());
    rows.push(AnovaLmRow {
        df_resid: fits[0].df_resid,
        ssr: rss_norm[0] * raw_scale0,
        df_diff: None,
        ss_diff: None,
        f_statistic: None,
        p_value: None,
    });

    for idx in 1..fits.len() {
        let df_diff = fits[idx - 1].df_resid - fits[idx].df_resid;
        let ss_diff_norm = rss_norm[idx - 1] - rss_norm[idx];
        let ss_diff = ss_diff_norm * raw_scale0;
        let f_stat = if scale_norm > 0.0 {
            (ss_diff_norm / df_diff) / scale_norm
        } else if ss_diff_norm > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let p_val = if !f_stat.is_finite() {
            0.0
        } else if f_stat <= 0.0 {
            1.0
        } else {
            FisherF::new(df_diff, scale_df)?.sf(f_stat).clamp(0.0, 1.0)
        };
        rows.push(AnovaLmRow {
            df_resid: fits[idx].df_resid,
            ssr: rss_norm[idx] * raw_scale0,
            df_diff: Some(df_diff),
            ss_diff: Some(ss_diff),
            f_statistic: Some(f_stat),
            p_value: Some(p_val),
        });
    }

    Ok(AnovaLmResult {
        rows,
        scale: scale_norm * raw_scale0,
        scale_df,
    })
}
