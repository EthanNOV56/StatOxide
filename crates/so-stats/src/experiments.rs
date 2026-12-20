//! Online experimentation, power & sample-size planning, variance reduction
//! (CUPED & Lin's interacted CUPAC with HC2 SEs), clustered Delta-method ratio
//! metrics, always-valid sequential testing (Johari mSPRT), and Lan–DeMets
//! group-sequential alpha-spending boundaries.

use std::f64::consts::{E, PI};

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_positive,
    validate_probability,
};
use so_dist::{ContinuousDist, NoncentralT, Normal, StudentT};
use so_linalg::{
    Mat, MatRef, col_ref_from_slice, gram_xtwx, mat_vec_mul_into, quad_form, validate_finite_mat,
};
use so_optim::brent_root;
use so_special::{
    NeumaierSum, gauss_legendre_nodes_weights, norm_cdf, norm_isf, norm_ppf, norm_sf,
};

use crate::descriptive::{
    mean_and_sse, mean_unchecked, validate_alpha, validate_finite_scalar, validate_min_len_finite,
    validate_non_empty_finite, validate_same_len_finite,
};

/// Schoenfeld log-rank survival trial sample-size calculation result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogRankSampleSize {
    /// Required total number of observed failure events $D$.
    pub required_events: usize,
    /// Total randomized sample size $N = \lceil D / p_{\mathrm{event}} \rceil$.
    pub total_sample_size: usize,
    /// Treatment arm sample size $n_T$.
    pub n_treatment: usize,
    /// Control arm sample size $n_C$.
    pub n_control: usize,
}

/// Variance-reduced A/B test summary returned by [`cuped_ab_test`] and [`cupac_lin_ab_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CupedResult {
    /// Optimal pooled covariate slope $\hat{\theta}$ for univariate CUPED (`None` for multivariate Lin CUPAC).
    pub theta: Option<f64>,
    /// Covariate-adjusted average treatment effect (ATE) estimate.
    pub ate: f64,
    /// Covariate-adjusted standard error (Welch SE for CUPED, HC2 SE for Lin CUPAC).
    pub std_error: f64,
    /// Unadjusted difference-in-means ATE estimate $\bar{Y}_T - \bar{Y}_C$.
    pub raw_ate: f64,
    /// Unadjusted standard error of $\bar{Y}_T - \bar{Y}_C$.
    pub raw_std_error: f64,
    /// Exact percentage variance reduction $100 \cdot (1 - \mathrm{SE}_{\mathrm{adj}}^2 / \mathrm{SE}_{\mathrm{raw}}^2)$.
    pub variance_reduction_pct: f64,
    /// Hypothesis test and confidence interval for the adjusted ATE.
    pub test: HypothesisTest,
}

/// Clustered Delta-method ratio-metric A/B test summary returned by [`ratio_metric_ab_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RatioMetricResult {
    /// Control ratio estimate $\hat{R}_C = \bar{N}_C / \bar{D}_C$.
    pub ratio_ctrl: f64,
    /// Treatment ratio estimate $\hat{R}_T = \bar{N}_T / \bar{D}_T$.
    pub ratio_trt: f64,
    /// Absolute difference $\hat{R}_T - \hat{R}_C$.
    pub diff: f64,
    /// Relative lift $(\hat{R}_T - \hat{R}_C) / \hat{R}_C$.
    pub rel_lift: f64,
    /// Delta-method standard error of $\hat{R}_T - \hat{R}_C$.
    pub std_error: f64,
    /// Asymptotic normal hypothesis test and confidence interval for $\hat{R}_T - \hat{R}_C$.
    pub test: HypothesisTest,
}

/// Always-valid sequential test evaluation returned by [`msprt_normal`] and [`msprt_stream`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MsprtResult {
    /// Sample size $n$ at the current observation time.
    pub n: usize,
    /// Observed sample mean difference $\bar{\Delta}_n$.
    pub diff_mean: f64,
    /// Gaussian mixture likelihood ratio $\Lambda_n$ (non-negative martingale under $H_0$).
    pub likelihood_ratio: f64,
    /// Anytime-valid p-value $p_n^{\mathrm{av}} \in [0, 1]$ valid under arbitrary continuous monitoring.
    pub always_valid_p: f64,
    /// Whether $H_0$ is rejected at level $\alpha$ ($p_n^{\mathrm{av}} \le \alpha$).
    pub rejected: bool,
    /// Always-valid $(1 - \alpha)$ confidence sequence interval for the true effect $\theta$.
    pub conf_seq: ConfInt,
}

/// Lan–DeMets (1983) alpha-spending function family for [`group_sequential_bounds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaSpending {
    /// O'Brien–Fleming spending $\alpha^*(t) = 4 \bar{\Phi}(z_{1 - \alpha/4} / \sqrt{t})$ (two-sided).
    #[default]
    OBrienFleming,
    /// Pocock spending $\alpha^*(t) = \alpha \ln(1 + (e - 1) t)$.
    Pocock,
}

/// Single interim-look boundary row returned by [`group_sequential_bounds`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroupSequentialBound {
    /// 1-based interim analysis stage index.
    pub stage: usize,
    /// Information fraction $t_k \in (0, 1]$.
    pub info_frac: f64,
    /// Cumulative two-sided alpha spent $\alpha^*(t_k)$.
    pub alpha_spent: f64,
    /// Incremental alpha spent at stage $k$: $\alpha^*(t_k) - \alpha^*(t_{k-1})$.
    pub incremental_alpha: f64,
    /// Exact two-sided critical $Z$-boundary $c_k > 0$ accounting for Brownian increment correlation.
    pub z_bound: f64,
    /// Nominal two-sided p-value threshold $2 \bar{\Phi}(c_k)$ at stage $k$.
    pub nominal_p: f64,
}

// =============================================================================
// 1. Power & Sample Size
// =============================================================================

/// Two-sided Wald $z$-test statistical power for a true effect size `effect` with
/// standard error `se` at significance level `alpha`:
///
/// $$\operatorname{Power}(\delta, \mathrm{SE}, \alpha) = \bar{\Phi}(z_{1 - \alpha/2} - |\delta| / \mathrm{SE}) + \bar{\Phi}(z_{1 - \alpha/2} + |\delta| / \mathrm{SE}).$$
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if `effect`, `se`, or `alpha` is non-finite, or
/// [`SoError::InvalidInput`] if `se <= 0` or `alpha` does not lie strictly in `(0, 1)`.
pub fn statistical_power(effect: f64, se: f64, alpha: f64) -> SoResult<f64> {
    validate_finite_scalar("effect", effect)?;
    validate_positive("se", se)?;
    validate_alpha("alpha", alpha)?;
    if effect == 0.0 {
        return Ok(alpha);
    }
    let z_crit = norm_isf(0.5 * alpha);
    let mu = effect.abs() / se;
    Ok((norm_sf(z_crit - mu) + norm_sf(z_crit + mu)).clamp(alpha, 1.0))
}

/// Exact power of a balanced two-sample $t$-test with `n_per_group` observations per arm,
/// mean difference `delta`, common standard deviation `sigma > 0`, and level `alpha`,
/// evaluated via the exact [`NoncentralT`] distribution (matching R `power.t.test`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_per_group < 2`, `sigma <= 0`, or `alpha` is
/// outside `(0, 1)`, or [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn power_two_sample_mean(
    n_per_group: usize,
    delta: f64,
    sigma: f64,
    alpha: f64,
    alt: Alternative,
) -> SoResult<f64> {
    if n_per_group < 2 {
        return Err(SoError::InvalidInput(format!(
            "power_two_sample_mean requires n_per_group >= 2, got {n_per_group}"
        )));
    }
    validate_finite_scalar("delta", delta)?;
    validate_positive("sigma", sigma)?;
    validate_alpha("alpha", alpha)?;

    let nf = n_per_group as f64;
    let df = 2.0 * nf - 2.0;
    let nc = delta / (sigma * (2.0 / nf).sqrt());
    let central = StudentT::new(df)?;
    let nct = NoncentralT::new(df, nc)?;

    let power = match alt {
        Alternative::TwoSided => {
            let crit = central.isf(0.5 * alpha);
            nct.sf(crit) + nct.cdf(-crit)
        }
        Alternative::Greater => {
            let crit = central.isf(alpha);
            nct.sf(crit)
        }
        Alternative::Less => {
            let crit = central.ppf(alpha);
            nct.cdf(crit)
        }
    };
    Ok(power.clamp(0.0, 1.0))
}

/// Minimum per-group sample size $n \ge 2$ for a balanced two-sample $t$-test to achieve
/// at least `power` at significance level `alpha` (exact noncentral-$t$ search).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `delta == 0` (or wrong sign for a one-sided test),
/// `sigma <= 0`, `alpha` is outside `(0, 1)`, or `power` is not in `(alpha, 1)`.
pub fn sample_size_two_sample_mean(
    delta: f64,
    sigma: f64,
    alpha: f64,
    power: f64,
    alt: Alternative,
) -> SoResult<usize> {
    validate_finite_scalar("delta", delta)?;
    validate_positive("sigma", sigma)?;
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_two_sample_mean requires power ({power}) > alpha ({alpha})"
        )));
    }
    match alt {
        Alternative::TwoSided if delta == 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_sample_mean requires non-zero delta".to_owned(),
            ));
        }
        Alternative::Greater if delta <= 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_sample_mean (Greater) requires delta > 0".to_owned(),
            ));
        }
        Alternative::Less if delta >= 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_sample_mean (Less) requires delta < 0".to_owned(),
            ));
        }
        _ => {}
    }

    let z_alpha = match alt {
        Alternative::TwoSided => norm_isf(0.5 * alpha),
        Alternative::Greater | Alternative::Less => norm_isf(alpha),
    };
    let z_beta = norm_ppf(power);
    let init =
        ((2.0 * (z_alpha + z_beta).powi(2) * (sigma / delta).powi(2)).ceil() as usize).max(2);

    let mut hi = init;
    while power_two_sample_mean(hi, delta, sigma, alpha, alt)? < power {
        hi = hi.saturating_mul(2).max(hi + 1);
        if hi > 100_000_000 {
            return Err(SoError::ConvergenceFailure {
                algorithm: "sample_size_two_sample_mean".to_owned(),
                iterations: 32,
                detail: "required sample size exceeds 1e8 per group".to_owned(),
            });
        }
    }
    let mut lo = if hi == init { 2 } else { hi / 2 };
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if power_two_sample_mean(mid, delta, sigma, alpha, alt)? >= power {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

/// Normal-approximation power for a balanced two-proportion $z$-test comparing `p1` vs `p2`
/// (`n_per_group` trials per arm, pooled null SE + unpooled alternative SE, matching R `power.prop.test`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n_per_group == 0`, `p1`/`p2` are outside `(0, 1)`,
/// or `alpha` is outside `(0, 1)`.
pub fn power_two_proportions(
    n_per_group: usize,
    p1: f64,
    p2: f64,
    alpha: f64,
    alt: Alternative,
) -> SoResult<f64> {
    if n_per_group == 0 {
        return Err(SoError::InvalidInput(
            "power_two_proportions requires n_per_group >= 1".to_owned(),
        ));
    }
    validate_alpha("p1", p1)?;
    validate_alpha("p2", p2)?;
    validate_alpha("alpha", alpha)?;

    let nf = n_per_group as f64;
    let p_bar = 0.5 * (p1 + p2);
    let se0 = (2.0 * p_bar * (1.0 - p_bar) / nf).sqrt();
    let se1 = ((p1 * (1.0 - p1) + p2 * (1.0 - p2)) / nf).sqrt();
    let diff = p2 - p1;

    let power = match alt {
        Alternative::TwoSided => {
            let z = norm_isf(0.5 * alpha);
            norm_sf((z * se0 - diff) / se1) + norm_cdf((-z * se0 - diff) / se1)
        }
        Alternative::Greater => {
            let z = norm_isf(alpha);
            norm_sf((z * se0 - diff) / se1)
        }
        Alternative::Less => {
            let z = norm_isf(alpha);
            norm_cdf((-z * se0 - diff) / se1)
        }
    };
    Ok(power.clamp(0.0, 1.0))
}

/// Minimum per-group sample size $n \ge 1$ for a balanced two-proportion test
/// comparing `p1` vs `p2` (matching R `power.prop.test`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `p1 == p2` (or wrong direction for one-sided tests),
/// `p1`/`p2`/`alpha`/`power` are outside `(0, 1)`, or `power <= alpha`.
pub fn sample_size_two_proportions(
    p1: f64,
    p2: f64,
    alpha: f64,
    power: f64,
    alt: Alternative,
) -> SoResult<usize> {
    validate_alpha("p1", p1)?;
    validate_alpha("p2", p2)?;
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_two_proportions requires power ({power}) > alpha ({alpha})"
        )));
    }
    let diff = p2 - p1;
    match alt {
        Alternative::TwoSided if diff == 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_proportions requires p1 != p2".to_owned(),
            ));
        }
        Alternative::Greater if diff <= 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_proportions (Greater) requires p2 > p1".to_owned(),
            ));
        }
        Alternative::Less if diff >= 0.0 => {
            return Err(SoError::InvalidInput(
                "sample_size_two_proportions (Less) requires p2 < p1".to_owned(),
            ));
        }
        _ => {}
    }

    let z_alpha = match alt {
        Alternative::TwoSided => norm_isf(0.5 * alpha),
        Alternative::Greater | Alternative::Less => norm_isf(alpha),
    };
    let z_beta = norm_ppf(power);
    let p_bar = 0.5 * (p1 + p2);
    let num = z_alpha * (2.0 * p_bar * (1.0 - p_bar)).sqrt()
        + z_beta * (p1 * (1.0 - p1) + p2 * (1.0 - p2)).sqrt();
    let init = ((num * num) / (diff * diff)).ceil().max(1.0) as usize;

    let mut hi = init;
    while power_two_proportions(hi, p1, p2, alpha, alt)? < power {
        hi = hi.saturating_mul(2).max(hi + 1);
        if hi > 100_000_000 {
            return Err(SoError::ConvergenceFailure {
                algorithm: "sample_size_two_proportions".to_owned(),
                iterations: 32,
                detail: "required sample size exceeds 1e8 per group".to_owned(),
            });
        }
    }
    let mut lo = if hi == init { 1 } else { hi / 2 };
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if power_two_proportions(mid, p1, p2, alpha, alt)? >= power {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

/// Schoenfeld (1981/1983) required event count and total sample size for a two-sided
/// log-rank survival trial with target `hazard_ratio != 1.0`, `allocation_ratio` ($n_T / n_C > 0$),
/// and overall probability of observing an event `event_prob` in `(0, 1]`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid parameters.
pub fn sample_size_log_rank(
    hazard_ratio: f64,
    alpha: f64,
    power: f64,
    allocation_ratio: f64,
    event_prob: f64,
) -> SoResult<LogRankSampleSize> {
    validate_positive("hazard_ratio", hazard_ratio)?;
    if (hazard_ratio - 1.0).abs() == 0.0 {
        return Err(SoError::InvalidInput(
            "sample_size_log_rank requires hazard_ratio != 1.0".to_owned(),
        ));
    }
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_log_rank requires power ({power}) > alpha ({alpha})"
        )));
    }
    validate_positive("allocation_ratio", allocation_ratio)?;
    validate_probability("event_prob", event_prob)?;
    if event_prob <= 0.0 {
        return Err(SoError::InvalidInput(
            "sample_size_log_rank requires event_prob > 0".to_owned(),
        ));
    }

    let z_alpha = norm_isf(0.5 * alpha);
    let z_beta = norm_ppf(power);
    let p_t = allocation_ratio / (1.0 + allocation_ratio);
    let p_c = 1.0 - p_t;
    let ln_hr = hazard_ratio.ln();
    let d_exact = ((z_alpha + z_beta).powi(2)) / (p_t * p_c * ln_hr * ln_hr);
    let required_events = d_exact.ceil().max(1.0) as usize;
    let total_sample_size = ((required_events as f64) / event_prob).ceil().max(2.0) as usize;
    let n_treatment = ((total_sample_size as f64) * p_t).ceil() as usize;
    let n_control = total_sample_size.saturating_sub(n_treatment);

    Ok(LogRankSampleSize {
        required_events,
        total_sample_size,
        n_treatment,
        n_control,
    })
}

// =============================================================================
// 2. CUPED & Lin (2013) Interacted CUPAC
// =============================================================================

/// Controlled-experiment Using Pre-Experiment Data (CUPED, Deng et al. 2013) two-arm A/B test.
///
/// Estimates the pooled within-arm optimal covariate slope
/// $\hat{\theta} = \frac{\sum_{C}(x-\bar{x}_C)(y-\bar{y}_C) + \sum_{T}(x-\bar{x}_T)(y-\bar{y}_T)}{\sum_{C}(x-\bar{x}_C)^2 + \sum_{T}(x-\bar{x}_T)^2}$,
/// adjusts outcomes $Y_i^{\mathrm{cuped}} = Y_i - \hat{\theta}(X_i - \bar{X})$, and performs
/// Welch two-sample inference on the adjusted ATE with exact variance reduction reporting.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if arm outcome/covariate lengths disagree,
/// [`SoError::InsufficientObservations`] if either arm has fewer than 2 units,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `alpha` lies outside `(0, 1)` or the adjusted standard error is zero.
pub fn cuped_ab_test(
    y_ctrl: &[f64],
    x_ctrl: &[f64],
    y_trt: &[f64],
    x_trt: &[f64],
    alpha: f64,
) -> SoResult<CupedResult> {
    validate_same_len_finite(
        "cuped_ab_test control",
        "y_ctrl",
        y_ctrl,
        "x_ctrl",
        x_ctrl,
        2,
    )?;
    validate_same_len_finite("cuped_ab_test treatment", "y_trt", y_trt, "x_trt", x_trt, 2)?;
    validate_alpha("alpha", alpha)?;

    let nc = y_ctrl.len() as f64;
    let nt = y_trt.len() as f64;
    let (my_c, sse_yc) = mean_and_sse(y_ctrl);
    let (my_t, sse_yt) = mean_and_sse(y_trt);
    let (mx_c, sse_xc) = mean_and_sse(x_ctrl);
    let (mx_t, sse_xt) = mean_and_sse(x_trt);

    let mut cov_num = NeumaierSum::new();
    for (&y, &x) in y_ctrl.iter().zip(x_ctrl.iter()) {
        cov_num.add((x - mx_c) * (y - my_c));
    }
    for (&y, &x) in y_trt.iter().zip(x_trt.iter()) {
        cov_num.add((x - mx_t) * (y - my_t));
    }
    let var_den = sse_xc + sse_xt;
    let theta = if var_den > 0.0 {
        cov_num.sum() / var_den
    } else {
        0.0
    };

    let x_grand = (nc * mx_c + nt * mx_t) / (nc + nt);
    let adj_c: Vec<f64> = y_ctrl
        .iter()
        .zip(x_ctrl.iter())
        .map(|(&y, &x)| y - theta * (x - x_grand))
        .collect();
    let adj_t: Vec<f64> = y_trt
        .iter()
        .zip(x_trt.iter())
        .map(|(&y, &x)| y - theta * (x - x_grand))
        .collect();

    let (ma_c, sse_ac) = mean_and_sse(&adj_c);
    let (ma_t, sse_at) = mean_and_sse(&adj_t);
    let va_c = sse_ac / (nc - 1.0);
    let va_t = sse_at / (nt - 1.0);
    let sc = va_c / nc;
    let st = va_t / nt;
    let adj_var = sc + st;
    if adj_var <= 0.0 {
        return Err(SoError::InvalidInput(
            "cuped_ab_test: adjusted outcomes have zero combined variance".to_owned(),
        ));
    }

    let ate = ma_t - ma_c;
    let std_error = adj_var.sqrt();
    let df = (adj_var * adj_var) / ((sc * sc) / (nc - 1.0) + (st * st) / (nt - 1.0));
    let t_stat = ate / std_error;
    let dist = StudentT::new(df)?;
    let p_value = (2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0);
    let half = dist.isf(0.5 * alpha) * std_error;
    let conf_int = Some(ConfInt::new(ate - half, ate + half, 1.0 - alpha)?);

    let raw_ate = my_t - my_c;
    let raw_var = (sse_yt / (nt - 1.0)) / nt + (sse_yc / (nc - 1.0)) / nc;
    let raw_std_error = raw_var.sqrt();
    let variance_reduction_pct = if raw_var > 0.0 {
        100.0 * (1.0 - adj_var / raw_var)
    } else {
        0.0
    };

    Ok(CupedResult {
        theta: Some(theta),
        ate,
        std_error,
        raw_ate,
        raw_std_error,
        variance_reduction_pct,
        test: HypothesisTest {
            test_name: "CUPED two-sample A/B test".to_owned(),
            statistic: t_stat,
            p_value,
            df: Some(df),
            alternative: Alternative::TwoSided,
            estimate: Some(ate),
            null_value: Some(0.0),
            conf_int,
        },
    })
}

/// Lin (2013) fully interacted regression-adjusted A/B test (CUPAC) with HC2
/// leverage-adjusted heteroskedasticity-robust standard errors.
///
/// Fits $Y_i = \alpha + \tau T_i + \gamma^\top \tilde{X}_i + \delta^\top (T_i \tilde{X}_i) + \varepsilon_i$
/// where $\tilde{X}_i = X_i - \bar{X}$ is grand-mean centered, via column-pivoted QR
/// (`ColPivQrSolver`), guaranteeing asymptotic efficiency at least as high as unadjusted
/// difference-in-means under arbitrary heterogeneity and model misspecification.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if row counts disagree,
/// [`SoError::InsufficientObservations`] if either arm has `< 2` units or residual `df < 1`,
/// [`SoError::InvalidInput`] if `covariates` has 0 columns, `alpha` is outside `(0, 1)`,
/// or HC2 SE is zero, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn cupac_lin_ab_test(
    y: &[f64],
    treat: &[bool],
    covariates: MatRef<'_, f64>,
    alpha: f64,
) -> SoResult<CupedResult> {
    validate_non_empty_finite("y", y)?;
    validate_alpha("alpha", alpha)?;
    let n = y.len();
    if treat.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "cupac_lin_ab_test treat".to_owned(),
            expected: n,
            actual: treat.len(),
        });
    }
    if covariates.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "cupac_lin_ab_test covariates rows".to_owned(),
            expected: n,
            actual: covariates.nrows(),
        });
    }
    let p = covariates.ncols();
    if p == 0 {
        return Err(SoError::InvalidInput(
            "cupac_lin_ab_test requires at least one covariate column".to_owned(),
        ));
    }
    validate_finite_mat("covariates", covariates)?;

    let mut y_ctrl = Vec::new();
    let mut y_trt = Vec::new();
    for (&yi, &tr) in y.iter().zip(treat.iter()) {
        if tr {
            y_trt.push(yi);
        } else {
            y_ctrl.push(yi);
        }
    }
    if y_ctrl.len() < 2 || y_trt.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cupac_lin_ab_test observations per arm".to_owned(),
            required: 2,
            actual: y_ctrl.len().min(y_trt.len()),
        });
    }

    // Center covariates at grand mean with two-part compensated residuals (shift-invariant).
    let mut centered_covs = vec![vec![0.0_f64; n]; p];
    let mut col_buf = vec![0.0_f64; n];
    for (j, slot_vec) in centered_covs.iter_mut().enumerate() {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = covariates[(i, j)];
        }
        let parts = so_linalg::accurate_mean_and_residuals(&col_buf)?;
        *slot_vec = parts.residuals;
    }

    // Build interacted design W = [1, T, X_c, T * X_c] of dimension n x (2 + 2p).
    let ncols = 2 + 2 * p;
    let mut w = Mat::<f64>::zeros(n, ncols);
    for (i, &tr) in treat.iter().enumerate() {
        let t_val = if tr { 1.0 } else { 0.0 };
        w[(i, 0)] = 1.0;
        w[(i, 1)] = t_val;
        for (j, col_c) in centered_covs.iter().enumerate() {
            let xc = col_c[i];
            w[(i, 2 + j)] = xc;
            w[(i, 2 + p + j)] = t_val * xc;
        }
    }

    let (qr, scales, _, w_eq) = so_linalg::factor_equilibrated_qr_mat(w.as_ref(), w.nrows())?;
    let rank = qr.rank();
    if n <= rank {
        return Err(SoError::InsufficientObservations {
            context: "cupac_lin_ab_test residual degrees of freedom".to_owned(),
            required: rank + 1,
            actual: n,
        });
    }

    let beta_eq = qr.solve_ls(col_ref_from_slice(y))?;
    let ate = beta_eq[1] / scales[1];

    // HC2 leverage-adjusted sandwich variance for beta[1] in equilibrated coordinates.
    let hat = qr.hat_diag()?;
    let mut pred = vec![0.0_f64; n];
    mat_vec_mul_into(w_eq.as_ref(), beta_eq.as_slice(), &mut pred)?;
    let mut omega = vec![0.0_f64; n];
    for (i, ((&yi, &pi), &hi)) in y.iter().zip(pred.iter()).zip(hat.iter()).enumerate() {
        if 1.0 - hi <= 1e-12 {
            return Err(SoError::NumericalInstability(format!(
                "cupac_lin_ab_test: HC2 leverage h[{i}] = {hi:.6} is too close to 1.0 for finite variance division"
            )));
        }
        let resid = yi - pi;
        omega[i] = (resid * resid) / (1.0 - hi);
    }

    let bread_eq = qr.xtx_pinv()?;
    let meat_eq = gram_xtwx(w_eq.as_ref(), &omega)?;
    let bread_row: Vec<f64> = (0..ncols).map(|a| bread_eq[(1, a)]).collect();
    let var_tau = quad_form(&bread_row, meat_eq.as_ref())?;
    let adj_var = var_tau / (scales[1] * scales[1]);
    if adj_var <= 0.0 {
        return Err(SoError::InvalidInput(
            "cupac_lin_ab_test: HC2 variance of treatment effect is zero".to_owned(),
        ));
    }

    let std_error = adj_var.sqrt();
    let df = (n - rank) as f64;
    let t_stat = ate / std_error;
    let dist = StudentT::new(df)?;
    let p_value = (2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0);
    let half = dist.isf(0.5 * alpha) * std_error;
    let conf_int = Some(ConfInt::new(ate - half, ate + half, 1.0 - alpha)?);

    let (my_c, sse_yc) = mean_and_sse(&y_ctrl);
    let (my_t, sse_yt) = mean_and_sse(&y_trt);
    let nc = y_ctrl.len() as f64;
    let nt = y_trt.len() as f64;
    let raw_ate = my_t - my_c;
    let raw_var = (sse_yt / (nt - 1.0)) / nt + (sse_yc / (nc - 1.0)) / nc;
    let raw_std_error = raw_var.sqrt();
    let variance_reduction_pct = if raw_var > 0.0 {
        100.0 * (1.0 - adj_var / raw_var)
    } else {
        0.0
    };

    Ok(CupedResult {
        theta: None,
        ate,
        std_error,
        raw_ate,
        raw_std_error,
        variance_reduction_pct,
        test: HypothesisTest {
            test_name: "Lin (2013) CUPAC interacted A/B test (HC2)".to_owned(),
            statistic: t_stat,
            p_value,
            df: Some(df),
            alternative: Alternative::TwoSided,
            estimate: Some(ate),
            null_value: Some(0.0),
            conf_int,
        },
    })
}

// =============================================================================
// 3. Delta Method Ratio Metrics
// =============================================================================

/// User-level clustered Delta-method ratio estimator returning `(ratio, delta_variance)`.
fn ratio_and_delta_var(num: &[f64], den: &[f64], label: &str) -> SoResult<(f64, f64)> {
    let n = num.len() as f64;
    let mean_n = mean_unchecked(num);
    let mean_d = mean_unchecked(den);
    if mean_d.abs() == 0.0 {
        return Err(SoError::InvalidInput(format!(
            "ratio_metric_ab_test: {label} denominator mean is zero"
        )));
    }
    let ratio = mean_n / mean_d;
    let mut sum_z2 = NeumaierSum::new();
    for (&ni, &di) in num.iter().zip(den.iter()) {
        let z = ni - ratio * di;
        sum_z2.add(z * z);
    }
    let var_r = sum_z2.sum() / (n * (n - 1.0) * mean_d * mean_d);
    Ok((ratio, var_r.max(0.0)))
}

/// Clustered Delta-method A/B test for user-level ratio metrics $\bar{N} / \bar{D}$
/// (e.g., CTR = clicks / impressions, revenue per session, Deng et al. 2018).
///
/// Evaluates the non-negative linearized score variance
/// $\widehat{\operatorname{Var}}(\hat{R}) = \frac{\sum_i (N_i - \hat{R} D_i)^2}{n(n-1)\bar{D}^2}$
/// avoiding covariance subtraction cancellation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if arm numerator/denominator lengths disagree,
/// [`SoError::InsufficientObservations`] if either arm has `< 2` units,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
/// either denominator mean is zero, `alpha` is outside `(0, 1)`, or combined SE is zero.
pub fn ratio_metric_ab_test(
    num_ctrl: &[f64],
    den_ctrl: &[f64],
    num_trt: &[f64],
    den_trt: &[f64],
    alpha: f64,
) -> SoResult<RatioMetricResult> {
    validate_same_len_finite(
        "ratio_metric_ab_test control",
        "num_ctrl",
        num_ctrl,
        "den_ctrl",
        den_ctrl,
        2,
    )?;
    validate_same_len_finite(
        "ratio_metric_ab_test treatment",
        "num_trt",
        num_trt,
        "den_trt",
        den_trt,
        2,
    )?;
    validate_alpha("alpha", alpha)?;

    let (ratio_ctrl, var_ctrl) = ratio_and_delta_var(num_ctrl, den_ctrl, "control")?;
    let (ratio_trt, var_trt) = ratio_and_delta_var(num_trt, den_trt, "treatment")?;
    let total_var = var_ctrl + var_trt;
    if total_var <= 0.0 {
        return Err(SoError::InvalidInput(
            "ratio_metric_ab_test: combined Delta-method variance is zero".to_owned(),
        ));
    }

    let diff = ratio_trt - ratio_ctrl;
    let rel_lift = if ratio_ctrl.abs() > 0.0 {
        diff / ratio_ctrl
    } else {
        0.0
    };
    let std_error = total_var.sqrt();
    let z = diff / std_error;
    let norm = Normal::standard();
    let p_value = (2.0 * norm.sf(z.abs())).clamp(0.0, 1.0);
    let half = norm.isf(0.5 * alpha) * std_error;
    let conf_int = Some(ConfInt::new(diff - half, diff + half, 1.0 - alpha)?);

    Ok(RatioMetricResult {
        ratio_ctrl,
        ratio_trt,
        diff,
        rel_lift,
        std_error,
        test: HypothesisTest {
            test_name: "Delta-method ratio metric A/B test".to_owned(),
            statistic: z,
            p_value,
            df: None,
            alternative: Alternative::TwoSided,
            estimate: Some(diff),
            null_value: Some(0.0),
            conf_int,
        },
    })
}

// =============================================================================
// 4. Always-Valid Sequential Testing (Johari mSPRT & Lan–DeMets Group Sequential)
// =============================================================================

/// Johari et al. (2017/2022) Gaussian mixture Sequential Probability Ratio Test (mSPRT).
///
/// Given sample mean difference `diff_mean` over `n >= 1` observations with per-observation
/// difference variance `diff_var > 0` (so $V_n = \mathrm{diff\_var} / n$), Gaussian mixing
/// prior variance `tau_sq > 0`, and anytime-valid Type-I error bound `alpha` in `(0, 1)`:
/// computes the exact mixture likelihood ratio $\Lambda_n$, anytime-valid p-value
/// $\min(1, 1/\Lambda_n)$, and exact dual always-valid $(1 - \alpha)$ confidence sequence.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n == 0`, `diff_var <= 0`, `tau_sq <= 0`, or `alpha`
/// lies outside `(0, 1)`, or [`SoError::NonFiniteInput`] on non-finite arguments.
pub fn msprt_normal(
    diff_mean: f64,
    diff_var: f64,
    n: usize,
    tau_sq: f64,
    alpha: f64,
) -> SoResult<MsprtResult> {
    if n == 0 {
        return Err(SoError::InvalidInput(
            "msprt_normal requires n >= 1".to_owned(),
        ));
    }
    validate_finite_scalar("diff_mean", diff_mean)?;
    validate_positive("diff_var", diff_var)?;
    validate_positive("tau_sq", tau_sq)?;
    validate_alpha("alpha", alpha)?;

    let v_n = diff_var / (n as f64);
    let v_plus_tau = v_n + tau_sq;
    let log_lr =
        0.5 * (v_n / v_plus_tau).ln() + (tau_sq * diff_mean * diff_mean) / (2.0 * v_n * v_plus_tau);
    let likelihood_ratio = if log_lr > 709.0 {
        f64::INFINITY
    } else {
        log_lr.exp()
    };
    let always_valid_p = if log_lr <= 0.0 {
        1.0
    } else {
        (-log_lr).exp().clamp(0.0, 1.0)
    };
    let rejected = always_valid_p <= alpha;

    let radius = ((v_n * v_plus_tau / tau_sq) * (-2.0 * alpha.ln() + (v_plus_tau / v_n).ln()))
        .max(0.0)
        .sqrt();
    let conf_seq = ConfInt::new(diff_mean - radius, diff_mean + radius, 1.0 - alpha)?;

    Ok(MsprtResult {
        n,
        diff_mean,
        likelihood_ratio,
        always_valid_p,
        rejected,
        conf_seq,
    })
}

/// Evaluate the Johari et al. (2017/2022) Gaussian mSPRT sequentially across a stream of
/// difference observations `diffs`, tracking the non-increasing running always-valid p-value
/// $p_t^{\mathrm{av}} = \min_{s \le t} \min(1, 1/\Lambda_s)$ and per-step confidence sequence.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `diffs` is empty,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `sigma_sq <= 0`, `tau_sq <= 0`, or `alpha` lies outside `(0, 1)`.
pub fn msprt_stream(
    diffs: &[f64],
    sigma_sq: f64,
    tau_sq: f64,
    alpha: f64,
) -> SoResult<Vec<MsprtResult>> {
    validate_min_len_finite("msprt_stream", "diffs", diffs, 1)?;
    validate_positive("sigma_sq", sigma_sq)?;
    validate_positive("tau_sq", tau_sq)?;
    validate_alpha("alpha", alpha)?;

    let mut out = Vec::with_capacity(diffs.len());
    let mut sum = NeumaierSum::new();
    let mut running_p = 1.0_f64;

    for (idx, &d) in diffs.iter().enumerate() {
        let n = idx + 1;
        sum.add(d);
        let mean_n = sum.sum() / (n as f64);
        let mut step = msprt_normal(mean_n, sigma_sq, n, tau_sq, alpha)?;
        running_p = running_p.min(step.always_valid_p);
        step.always_valid_p = running_p;
        step.rejected = running_p <= alpha;
        out.push(step);
    }
    Ok(out)
}

/// Lan–DeMets (1983) cumulative two-sided alpha-spending value $\alpha^*(t)$ for $t \in (0, 1]$.
#[inline]
fn alpha_spending_value(t: f64, alpha: f64, spending: AlphaSpending) -> f64 {
    match spending {
        AlphaSpending::OBrienFleming => {
            let z = norm_isf(0.25 * alpha);
            (4.0 * norm_sf(z / t.sqrt())).clamp(0.0, alpha)
        }
        AlphaSpending::Pocock => (alpha * ((E - 1.0) * t).ln_1p()).clamp(0.0, alpha),
    }
}

/// Exact two-sided Lan–DeMets (1983) group-sequential critical $Z$-boundaries via
/// recursive Gauss–Legendre Brownian-motion integration (Armitage–McPherson–Rowe /
/// Jennison & Turnbull 2000, Ch. 19).
///
/// Accounts exactly for the canonical correlation $\operatorname{Cov}(Z_j, Z_k) = \sqrt{t_j / t_k}$
/// across interim looks at strictly increasing information fractions `info_fracs` in `(0, 1]`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `info_fracs` is empty,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `info_fracs` is not strictly increasing inside `(0, 1]` or `alpha` lies outside `(0, 1)`.
pub fn group_sequential_bounds(
    info_fracs: &[f64],
    alpha: f64,
    spending: AlphaSpending,
) -> SoResult<Vec<GroupSequentialBound>> {
    validate_min_len_finite("group_sequential_bounds", "info_fracs", info_fracs, 1)?;
    validate_alpha("alpha", alpha)?;

    let mut prev_t = 0.0_f64;
    for (idx, &t) in info_fracs.iter().enumerate() {
        if t <= prev_t || t > 1.0 {
            return Err(SoError::InvalidInput(format!(
                "group_sequential_bounds: info_fracs must be strictly increasing in (0, 1], failed at index {idx} ({t})"
            )));
        }
        prev_t = t;
    }

    const N_QUAD: usize = 64;
    let (gl_x, gl_w) = gauss_legendre_nodes_weights(N_QUAD);
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();

    let mut bounds = Vec::with_capacity(info_fracs.len());
    let mut prev_spent = 0.0_f64;
    let mut prev_frac = 0.0_f64;
    // Quadrature nodes, weights, and continuation sub-density g_{k-1}(x) on [-b_{k-1}, b_{k-1}].
    let mut q_nodes: Vec<f64> = Vec::new();
    let mut q_weighted_g: Vec<f64> = Vec::new();

    for (stage_idx, &t) in info_fracs.iter().enumerate() {
        let spent = alpha_spending_value(t, alpha, spending);
        let inc_alpha = (spent - prev_spent).max(0.0);

        let z_bound = if inc_alpha <= 1e-16 {
            38.0
        } else if stage_idx == 0 {
            norm_isf(0.5 * inc_alpha)
        } else {
            let dt = t - prev_frac;
            let sqrt_dt = dt.sqrt();
            let sqrt_t = t.sqrt();

            let exit_prob = |c: f64| -> f64 {
                let bk = c * sqrt_t;
                let mut prob = 0.0_f64;
                for (&x, &wg) in q_nodes.iter().zip(q_weighted_g.iter()) {
                    prob += wg * (norm_sf((bk - x) / sqrt_dt) + norm_sf((bk + x) / sqrt_dt));
                }
                prob
            };

            let mut hi = 8.0_f64;
            while exit_prob(hi) > inc_alpha && hi < 40.0 {
                hi *= 1.5;
            }
            if exit_prob(0.0) <= inc_alpha {
                0.0
            } else if exit_prob(hi) >= inc_alpha {
                hi
            } else {
                brent_root(|c| exit_prob(c) - inc_alpha, 0.0, hi, 1e-10, 100)?
            }
        };

        let nominal_p = (2.0 * norm_sf(z_bound)).clamp(0.0, 1.0);
        bounds.push(GroupSequentialBound {
            stage: stage_idx + 1,
            info_frac: t,
            alpha_spent: spent,
            incremental_alpha: inc_alpha,
            z_bound,
            nominal_p,
        });

        // Propagate continuation sub-density to the next stage if more looks remain.
        if stage_idx + 1 < info_fracs.len() {
            let sqrt_t = t.sqrt();
            let bk = z_bound * sqrt_t;
            let next_nodes: Vec<f64> = gl_x.iter().map(|&u| bk * u).collect();
            let mut next_wg = Vec::with_capacity(N_QUAD);

            if stage_idx == 0 {
                let scale = inv_sqrt_2pi / sqrt_t;
                for (&y, &w) in next_nodes.iter().zip(gl_w.iter()) {
                    let z = y / sqrt_t;
                    let g = scale * (-0.5 * z * z).exp();
                    next_wg.push((bk * w) * g);
                }
            } else {
                let sqrt_dt = (t - prev_frac).sqrt();
                let scale = inv_sqrt_2pi / sqrt_dt;
                for (&y, &w) in next_nodes.iter().zip(gl_w.iter()) {
                    let mut g = 0.0_f64;
                    for (&x, &wg) in q_nodes.iter().zip(q_weighted_g.iter()) {
                        let d = (y - x) / sqrt_dt;
                        g += wg * scale * (-0.5 * d * d).exp();
                    }
                    next_wg.push((bk * w) * g);
                }
            }
            q_nodes = next_nodes;
            q_weighted_g = next_wg;
        }

        prev_spent = spent;
        prev_frac = t;
    }

    Ok(bounds)
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;

    use super::*;

    #[test]
    fn power_and_sample_size_roundtrip_accurately() {
        // Two-sample mean: delta=0.5, sigma=1.0, alpha=0.05, power=0.80 => n=64 per group (R power.t.test)
        let n_mean =
            sample_size_two_sample_mean(0.5, 1.0, 0.05, 0.80, Alternative::TwoSided).unwrap();
        assert_eq!(n_mean, 64);
        assert!(
            power_two_sample_mean(n_mean, 0.5, 1.0, 0.05, Alternative::TwoSided).unwrap() >= 0.80
        );
        assert!(
            power_two_sample_mean(n_mean - 1, 0.5, 1.0, 0.05, Alternative::TwoSided).unwrap()
                < 0.80
        );

        // Two proportions: p1=0.10, p2=0.15, alpha=0.05, power=0.80
        let n_prop =
            sample_size_two_proportions(0.10, 0.15, 0.05, 0.80, Alternative::TwoSided).unwrap();
        assert!((680..=700).contains(&n_prop), "n_prop={n_prop}");
        assert!(
            power_two_proportions(n_prop, 0.10, 0.15, 0.05, Alternative::TwoSided).unwrap() >= 0.80
        );

        // Schoenfeld log-rank: HR=0.7, alpha=0.05, power=0.80, 1:1 allocation => ~247 events
        let lr = sample_size_log_rank(0.7, 0.05, 0.80, 1.0, 0.5).unwrap();
        assert!(
            (245..=250).contains(&lr.required_events),
            "D={}",
            lr.required_events
        );
        assert_eq!(lr.total_sample_size, 2 * lr.required_events);
    }

    #[test]
    fn cuped_and_lin_cupac_achieve_theoretical_variance_reduction() {
        let mut rng = SoRng::seed(1234);
        let n_arm = 200;
        let x_ctrl: Vec<f64> = (0..n_arm).map(|_| rng.standard_normal()).collect();
        let y_ctrl: Vec<f64> = x_ctrl
            .iter()
            .map(|&x| 2.0 * x + 0.5 * rng.standard_normal())
            .collect();
        let x_trt: Vec<f64> = (0..n_arm).map(|_| rng.standard_normal()).collect();
        let y_trt: Vec<f64> = x_trt
            .iter()
            .map(|&x| 0.35 + 2.0 * x + 0.5 * rng.standard_normal())
            .collect();

        // Theoretical R^2 = 4 / (4 + 0.25) = 94.1% variance reduction!
        let cuped = cuped_ab_test(&y_ctrl, &x_ctrl, &y_trt, &x_trt, 0.05).unwrap();
        assert!((cuped.theta.unwrap() - 2.0).abs() < 0.15);
        assert!(cuped.variance_reduction_pct > 90.0);
        assert!(cuped.std_error < 0.35 * cuped.raw_std_error);
        assert!(cuped.test.conf_int.unwrap().contains(0.35));

        // Lin CUPAC on the same data matches CUPED closely
        let mut y_all = y_ctrl.clone();
        y_all.extend_from_slice(&y_trt);
        let mut treat = vec![false; n_arm];
        treat.extend(std::iter::repeat_n(true, n_arm));
        let mut x_all = Mat::<f64>::zeros(2 * n_arm, 1);
        for (i, &v) in x_ctrl.iter().chain(x_trt.iter()).enumerate() {
            x_all[(i, 0)] = v;
        }
        let lin = cupac_lin_ab_test(&y_all, &treat, x_all.as_ref(), 0.05).unwrap();
        assert!(lin.variance_reduction_pct > 90.0);
        assert!((lin.ate - cuped.ate).abs() < 0.05);
        assert!(lin.test.conf_int.unwrap().contains(0.35));
    }

    #[test]
    fn ratio_metric_msprt_and_lan_demets_group_sequential_bounds() {
        // Delta-method ratio metric with clear CTR lift (0.10 -> 0.14)
        let mut rng = SoRng::seed(55);
        let n = 300;
        let den_c: Vec<f64> = (0..n).map(|_| 5.0 + 10.0 * rng.next_f64()).collect();
        let num_c: Vec<f64> = den_c
            .iter()
            .map(|&d| (0.10 * d + 0.2 * rng.standard_normal()).max(0.0))
            .collect();
        let den_t: Vec<f64> = (0..n).map(|_| 5.0 + 10.0 * rng.next_f64()).collect();
        let num_t: Vec<f64> = den_t
            .iter()
            .map(|&d| (0.14 * d + 0.2 * rng.standard_normal()).max(0.0))
            .collect();
        let rm = ratio_metric_ab_test(&num_c, &den_c, &num_t, &den_t, 0.05).unwrap();
        assert!((rm.diff - 0.04).abs() < 0.01);
        assert!(rm.test.p_value < 1e-10);

        // mSPRT duality: 0 outside conf_seq iff rejected
        let m_null = msprt_normal(0.01, 1.0, 500, 0.1, 0.05).unwrap();
        assert!(!m_null.rejected);
        assert!(m_null.conf_seq.contains(0.0));

        let m_sig = msprt_normal(0.25, 1.0, 500, 0.1, 0.05).unwrap();
        assert!(m_sig.rejected);
        assert!(!m_sig.conf_seq.contains(0.0));

        // mSPRT stream Type-I error empirical check over 150 null experiments (anytime peeking!)
        let mut false_pos = 0usize;
        for trial in 0..150u64 {
            let mut trng = SoRng::seed(10_000 + trial);
            let stream: Vec<f64> = (0..80).map(|_| trng.standard_normal()).collect();
            let res = msprt_stream(&stream, 1.0, 0.25, 0.05).unwrap();
            if res.last().unwrap().rejected {
                false_pos += 1;
            }
        }
        assert!(
            false_pos <= 12,
            "excessive anytime false positives: {false_pos}/150"
        );

        // Lan-DeMets 2-look exact table values at alpha = 0.05:
        // OBF: [2.963, 1.969], Pocock: [2.157, 2.201]
        let obf = group_sequential_bounds(&[0.5, 1.0], 0.05, AlphaSpending::OBrienFleming).unwrap();
        assert!(
            (obf[0].z_bound - 2.9626).abs() < 2e-3,
            "OBF1={}",
            obf[0].z_bound
        );
        assert!(
            (obf[1].z_bound - 1.9686).abs() < 3e-3,
            "OBF2={}",
            obf[1].z_bound
        );

        let poc = group_sequential_bounds(&[0.5, 1.0], 0.05, AlphaSpending::Pocock).unwrap();
        assert!(
            (poc[0].z_bound - 2.157).abs() < 2e-3,
            "POC1={}",
            poc[0].z_bound
        );
        assert!(
            (poc[1].z_bound - 2.201).abs() < 5e-3,
            "POC2={}",
            poc[1].z_bound
        );
    }

    #[test]
    fn statistical_power_exact_null_scale_invariance_overflow_and_negatives() {
        // Exact 0-ULP null equality: Power(0, se, alpha) == alpha.
        assert_eq!(statistical_power(0.0, 0.25, 0.05).unwrap(), 0.05);
        assert_eq!(statistical_power(-0.0, 1.0, 0.01).unwrap(), 0.01);

        // Sign symmetry and (c * effect, c * se) scale invariance.
        let p_pos = statistical_power(0.5, 0.2, 0.05).unwrap();
        let p_neg = statistical_power(-0.5, 0.2, 0.05).unwrap();
        assert_eq!(p_pos, p_neg);
        let p_sc = statistical_power(5.0e100, 2.0e100, 0.05).unwrap();
        assert!((p_pos - p_sc).abs() < 1e-15);

        // At |effect| / se == z_{1 - alpha/2}, power = 0.5 + norm_sf(2 * z_crit) > 0.5.
        let zc = norm_isf(0.025);
        let p_mid = statistical_power(zc, 1.0, 0.05).unwrap();
        assert!((p_mid - (0.5 + norm_sf(2.0 * zc))).abs() < 1e-15);

        // Extreme finite |effect| / se overflowing to +Inf cleanly saturates to 1.0.
        assert_eq!(statistical_power(1.0e300, 1.0e-300, 0.05).unwrap(), 1.0);

        // Negative validation checks.
        assert!(matches!(
            statistical_power(1.0, 0.0, 0.05),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            statistical_power(1.0, -0.5, 0.05),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            statistical_power(1.0, 0.5, 0.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            statistical_power(1.0, 0.5, 1.0),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            statistical_power(f64::NAN, 0.5, 0.05),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            statistical_power(f64::INFINITY, 0.5, 0.05),
            Err(SoError::NonFiniteInput { .. })
        ));
    }
}
