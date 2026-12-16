//! DoWhy-style causal refutation tests (placebo treatment, random common cause,
//! data subset, bootstrap, dummy outcome), VanderWeele & Ding (2017) E-values,
//! and Cinelli & Hazlett (2020) omitted variable bias sensitivity analysis &
//! covariate benchmarking.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_negative, validate_positive,
};
use so_linalg::MatRef;

use crate::utils::{
    append_col, mean_slice, normal_two_sided_p, student_t_crit, student_t_two_sided_p, subset_mat,
    subset_slice, validate_alpha, validate_vec_len, validate_x_and_y,
};

/// Result of a simulation-based causal refutation test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RefutationResult {
    /// Human-readable refutation method name.
    pub method: String,
    /// Original causal effect estimate on the unaltered dataset.
    pub original_estimate: f64,
    /// Mean causal effect estimate across `n_sims` refuted datasets.
    pub refuted_estimate: f64,
    /// Empirical standard deviation of estimates across refuted datasets.
    pub std_error: f64,
    /// Two-sided significance p-value against the refuter's null expectation
    /// (`0.0` for placebo/dummy refuters; `original_estimate` for stability refuters).
    pub p_value: f64,
    /// Whether the estimator passed the refutation check (`p_value >= alpha`).
    pub passed: bool,
    /// Number of simulation draws executed.
    pub n_sims: usize,
    /// All per-simulation refuted estimates.
    pub simulated_estimates: Vec<f64>,
}

fn finalize_refutation(
    method: &str,
    original_estimate: f64,
    null_target: f64,
    simulated_estimates: Vec<f64>,
    alpha: f64,
) -> RefutationResult {
    let n_sims = simulated_estimates.len();
    let refuted_estimate = mean_slice(&simulated_estimates);
    let std_error = if n_sims >= 2 {
        let var = simulated_estimates
            .iter()
            .map(|&v| (v - refuted_estimate).powi(2))
            .sum::<f64>()
            / ((n_sims - 1) as f64);
        var.max(0.0).sqrt()
    } else {
        0.0
    };

    let scale_ref = original_estimate
        .abs()
        .max(refuted_estimate.abs())
        .max(null_target.abs());
    let se_tol = 64.0 * f64::EPSILON * scale_ref;
    let p_value = if std_error > se_tol && std_error > 0.0 {
        let z = (null_target - refuted_estimate) / std_error;
        normal_two_sided_p(z)
    } else if (null_target - refuted_estimate).abs() <= se_tol {
        1.0
    } else {
        0.0
    };

    RefutationResult {
        method: method.to_owned(),
        original_estimate,
        refuted_estimate,
        std_error,
        p_value,
        passed: p_value >= alpha,
        n_sims,
        simulated_estimates,
    }
}

fn validate_refuter_inputs(
    context: &str,
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    n_sims: usize,
    alpha: f64,
) -> SoResult<usize> {
    let (n, _) = validate_x_and_y(context, x, y)?;
    validate_vec_len(&format!("{context} treat"), treat.len(), n)?;
    validate_finite_slice(&format!("{context} treat"), treat)?;
    if n_sims == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: n_sims must be >= 1, got 0"
        )));
    }
    validate_alpha(context, alpha)?;
    Ok(n)
}

/// Placebo treatment refuter: randomly permutes `treat` across `n_sims` deterministic
/// Rayon draws and tests whether the refuted estimate collapses to `0.0`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or if the supplied `estimator` returns an error.
pub fn placebo_treatment_refuter<F>(
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    estimator: F,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<RefutationResult>
where
    F: Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Sync,
{
    let _ = validate_refuter_inputs("placebo_treatment_refuter", y, treat, x, n_sims, alpha)?;
    let original = estimator(y, treat, x)?;
    let streams = SoRng::seed(seed).split_streams(n_sims);

    let draws: Vec<SoResult<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut t_perm = treat.to_vec();
            rng.shuffle(&mut t_perm);
            estimator(y, &t_perm, x)
        })
        .collect();

    let mut sims = Vec::with_capacity(n_sims);
    for d in draws {
        sims.push(d?);
    }
    Ok(finalize_refutation(
        "Placebo Treatment Refuter",
        original,
        0.0,
        sims,
        alpha,
    ))
}

/// Random common cause refuter: appends an independent standard normal confounder column
/// to `x` across `n_sims` deterministic draws and tests stability against `original_estimate`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or if the supplied `estimator` returns an error.
pub fn random_common_cause_refuter<F>(
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    estimator: F,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<RefutationResult>
where
    F: Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Sync,
{
    let n = validate_refuter_inputs("random_common_cause_refuter", y, treat, x, n_sims, alpha)?;
    let original = estimator(y, treat, x)?;
    let streams = SoRng::seed(seed).split_streams(n_sims);

    let draws: Vec<SoResult<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let noise: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
            let x_aug = append_col(x, &noise);
            estimator(y, treat, x_aug.as_ref())
        })
        .collect();

    let mut sims = Vec::with_capacity(n_sims);
    for d in draws {
        sims.push(d?);
    }
    Ok(finalize_refutation(
        "Random Common Cause Refuter",
        original,
        original,
        sims,
        alpha,
    ))
}

/// Data subset refuter: repeatedly subsamples `subset_fraction` of rows without replacement
/// across `n_sims` draws and verifies estimate stability against `original_estimate`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, invalid `subset_fraction` outside `(0, 1)`, or
/// estimator failure.
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit refutation signature matching DoWhy parameters without wrapper boilerplate"
)]
pub fn data_subset_refuter<F>(
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    estimator: F,
    subset_fraction: f64,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<RefutationResult>
where
    F: Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Sync,
{
    let n = validate_refuter_inputs("data_subset_refuter", y, treat, x, n_sims, alpha)?;
    if !subset_fraction.is_finite() || subset_fraction <= 0.0 || subset_fraction >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "data_subset_refuter: subset_fraction must lie strictly in (0, 1), got {subset_fraction}"
        )));
    }
    let k = ((n as f64) * subset_fraction).round() as usize;
    if k < 2 || k >= n {
        return Err(SoError::InsufficientObservations {
            context: "data_subset_refuter subsample".to_owned(),
            required: 2,
            actual: k,
        });
    }

    let original = estimator(y, treat, x)?;
    let streams = SoRng::seed(seed).split_streams(n_sims);

    let draws: Vec<SoResult<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut rows = rng.sample_indices_without_replacement(n, k)?;
            rows.sort_unstable();
            let y_sub = subset_slice(y, &rows);
            let t_sub = subset_slice(treat, &rows);
            let x_sub = subset_mat(x, &rows);
            estimator(&y_sub, &t_sub, x_sub.as_ref())
        })
        .collect();

    let mut sims = Vec::with_capacity(n_sims);
    for d in draws {
        sims.push(d?);
    }
    Ok(finalize_refutation(
        "Data Subset Refuter",
        original,
        original,
        sims,
        alpha,
    ))
}

/// Bootstrap refuter: resamples `n` observations with replacement across `n_sims` draws
/// and verifies stability against `original_estimate`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or estimator failure.
pub fn bootstrap_refuter<F>(
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    estimator: F,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<RefutationResult>
where
    F: Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Sync,
{
    let n = validate_refuter_inputs("bootstrap_refuter", y, treat, x, n_sims, alpha)?;
    let original = estimator(y, treat, x)?;
    let streams = SoRng::seed(seed).split_streams(n_sims);

    let draws: Vec<SoResult<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let rows = rng.sample_indices_with_replacement(n, n)?;
            let y_b = subset_slice(y, &rows);
            let t_b = subset_slice(treat, &rows);
            let x_b = subset_mat(x, &rows);
            estimator(&y_b, &t_b, x_b.as_ref())
        })
        .collect();

    let mut sims = Vec::with_capacity(n_sims);
    for d in draws {
        sims.push(d?);
    }
    Ok(finalize_refutation(
        "Bootstrap Refuter",
        original,
        original,
        sims,
        alpha,
    ))
}

/// Dummy outcome refuter: replaces `y` with independent Gaussian noise matched to the
/// empirical mean and standard deviation of `y` across `n_sims` draws and tests whether
/// the estimated effect collapses to `0.0`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or estimator failure.
pub fn dummy_outcome_refuter<F>(
    y: &[f64],
    treat: &[f64],
    x: MatRef<'_, f64>,
    estimator: F,
    n_sims: usize,
    alpha: f64,
    seed: u64,
) -> SoResult<RefutationResult>
where
    F: Fn(&[f64], &[f64], MatRef<'_, f64>) -> SoResult<f64> + Sync,
{
    let n = validate_refuter_inputs("dummy_outcome_refuter", y, treat, x, n_sims, alpha)?;
    let original = estimator(y, treat, x)?;
    let y_mean = mean_slice(y);
    let y_rms = (y.iter().map(|&v| v * v).sum::<f64>() / (n as f64)).sqrt();
    let y_sd_raw = if n >= 2 {
        (y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / ((n - 1) as f64))
            .max(0.0)
            .sqrt()
    } else {
        0.0
    };
    let y_sd = if y_sd_raw.is_finite() && y_sd_raw > 0.0 {
        y_sd_raw
    } else if y_rms.is_finite() && y_rms > 0.0 {
        y_rms
    } else {
        1.0
    };

    let streams = SoRng::seed(seed).split_streams(n_sims);
    let draws: Vec<SoResult<f64>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let y_dummy: Vec<f64> = (0..n)
                .map(|_| y_mean + y_sd * rng.standard_normal())
                .collect();
            estimator(&y_dummy, treat, x)
        })
        .collect();

    let mut sims = Vec::with_capacity(n_sims);
    for d in draws {
        sims.push(d?);
    }
    Ok(finalize_refutation(
        "Dummy Outcome Refuter",
        original,
        0.0,
        sims,
        alpha,
    ))
}

// ============================================================================
// VanderWeele & Ding (2017) E-Value
// ============================================================================

/// Effect-measure scale for VanderWeele & Ding (2017) E-value conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EValueScale {
    /// Risk ratio $\mathrm{RR} > 0$ (exact without approximation).
    RiskRatio,
    /// Odds ratio $\mathrm{OR} > 0$ for common outcomes ($\mathrm{RR} \approx \sqrt{\mathrm{OR}}$).
    OddsRatio,
    /// Odds ratio $\mathrm{OR} > 0$ under rare-outcome assumption ($\mathrm{RR} \approx \mathrm{OR}$).
    OddsRatioRare,
    /// Hazard ratio $\mathrm{HR} > 0$ for common outcomes
    /// ($\mathrm{RR} \approx (1 - 0.5^{\sqrt{\mathrm{HR}}}) / (1 - 0.5^{\sqrt{1 / \mathrm{HR}}})$).
    HazardRatio,
    /// Hazard ratio $\mathrm{HR} > 0$ under rare-outcome assumption ($\mathrm{RR} \approx \mathrm{HR}$).
    HazardRatioRare,
    /// Standardized mean difference (Cohen's $d \in \mathbb{R}$, $\mathrm{RR} \approx \exp(0.91 d)$).
    Smd,
}

/// VanderWeele & Ding (2017) E-value sensitivity result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EValueResult {
    /// E-value for the point estimate ($\ge 1.0$).
    pub e_value_point: f64,
    /// E-value for the confidence interval bound closest to the null (if supplied; `1.0` if CI crosses null).
    pub e_value_ci: Option<f64>,
    /// Approximate risk ratio corresponding to the point estimate.
    pub approx_rr: f64,
    /// Scale used for conversion.
    pub scale: EValueScale,
}

fn convert_to_rr(value: f64, scale: EValueScale) -> SoResult<f64> {
    if !value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "e_value input".to_owned(),
            index: 0,
        });
    }
    match scale {
        EValueScale::RiskRatio | EValueScale::OddsRatioRare | EValueScale::HazardRatioRare => {
            validate_positive("ratio estimate", value)?;
            Ok(value)
        }
        EValueScale::OddsRatio => {
            validate_positive("odds ratio", value)?;
            Ok(value.sqrt())
        }
        EValueScale::HazardRatio => {
            validate_positive("hazard ratio", value)?;
            let num = 1.0 - 0.5_f64.powf(value.sqrt());
            let den = 1.0 - 0.5_f64.powf((1.0 / value).sqrt());
            if den <= 0.0 || !num.is_finite() || !den.is_finite() {
                return Err(SoError::NumericalInstability(
                    "hazard ratio conversion overflowed".to_owned(),
                ));
            }
            Ok(num / den)
        }
        EValueScale::Smd => {
            let rr = (0.91 * value).exp();
            if !rr.is_finite() || rr <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "SMD to risk-ratio conversion overflowed".to_owned(),
                ));
            }
            Ok(rr)
        }
    }
}

fn e_value_from_rr(rr: f64) -> f64 {
    let r = if rr >= 1.0 { rr } else { 1.0 / rr };
    r + (r * (r - 1.0)).max(0.0).sqrt()
}

/// Compute the exact VanderWeele & Ding (2017) E-value for an effect estimate and optional
/// confidence-interval bound closest to the null.
///
/// The E-value is the minimum strength of association on the risk-ratio scale that an
/// unmeasured confounder would need with both treatment and outcome, conditional on
/// measured covariates, to fully explain away the observed association.
///
/// # Errors
///
/// Returns [`SoError`] on non-finite inputs or non-positive ratios for ratio scales.
pub fn e_value(estimate: f64, ci_bound: Option<f64>, scale: EValueScale) -> SoResult<EValueResult> {
    let approx_rr = convert_to_rr(estimate, scale)?;
    let e_value_point = e_value_from_rr(approx_rr);

    let e_value_ci = match ci_bound {
        None => None,
        Some(bound) => {
            let rr_ci = convert_to_rr(bound, scale)?;
            let crosses_null = (approx_rr >= 1.0 && rr_ci <= 1.0)
                || (approx_rr <= 1.0 && rr_ci >= 1.0)
                || (approx_rr - 1.0).abs() <= 1e-15;
            if crosses_null {
                Some(1.0)
            } else {
                Some(e_value_from_rr(rr_ci))
            }
        }
    };

    Ok(EValueResult {
        e_value_point,
        e_value_ci,
        approx_rr,
        scale,
    })
}

// ============================================================================
// Cinelli & Hazlett (2020) Omitted Variable Bias Sensitivity Analysis
// ============================================================================

/// Result of Cinelli & Hazlett (2020, *JRSS-B*) omitted variable bias sensitivity analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CinelliHazlettResult {
    /// Original point estimate $\hat{\tau}$.
    pub estimate: f64,
    /// Original standard error $\widehat{\mathrm{SE}}(\hat{\tau})$.
    pub se: f64,
    /// Residual degrees of freedom $\mathrm{df}$.
    pub df: f64,
    /// Original $t$-statistic $\hat{\tau} / \widehat{\mathrm{SE}}$.
    pub t_stat: f64,
    /// Partial $R^2$ of treatment with outcome given observed covariates: $R^2_{Y \sim D \mid X}$.
    pub partial_r2_yd_x: f64,
    /// Robustness Value $RV_q$: minimum equal partial $R^2$ required to reduce the estimate by fraction `q`.
    pub rv_q: f64,
    /// Robustness Value $RV_{q,\alpha}$: minimum equal partial $R^2$ required to bring the
    /// $(1 - \alpha)$ CI to `(1 - q) * estimate` (`0.0` if already insignificant).
    pub rv_q_alpha: f64,
    /// Target effect reduction fraction $q$.
    pub q: f64,
    /// Significance level $\alpha$.
    pub alpha: f64,
    /// Assumed confounder partial $R^2$ with treatment $R^2_{D \sim Z \mid X}$.
    pub r2_dz: f64,
    /// Assumed confounder partial $R^2$ with outcome $R^2_{Y \sim Z \mid D, X}$.
    pub r2_yz_dx: f64,
    /// Worst-case omitted variable bias magnitude $|\widehat{\text{bias}}|$.
    pub bias_magnitude: f64,
    /// Bias-adjusted estimate moving toward zero.
    pub adjusted_estimate: f64,
    /// Confounder-adjusted standard error (with $\mathrm{df} - 1$).
    pub adjusted_se: f64,
    /// Bias-adjusted $t$-statistic.
    pub adjusted_t_stat: f64,
    /// Two-sided $p$-value of the bias-adjusted estimate on $\mathrm{df} - 1$ degrees of freedom.
    pub adjusted_p_value: f64,
}

/// Benchmarked confounder sensitivity result derived from an observed covariate $X_j$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkConfounderResult {
    /// Implied confounder partial $R^2_{D \sim Z \mid X}$.
    pub r2_dz: f64,
    /// Exact conservative bound on confounder partial $R^2_{Y \sim Z \mid D, X}$.
    pub r2_yz_dx: f64,
    /// Multiplier $k_D$ relative to benchmark covariate's treatment explanatory power.
    pub k_d: f64,
    /// Multiplier $k_Y$ relative to benchmark covariate's outcome explanatory power.
    pub k_y: f64,
    /// Full Cinelli–Hazlett sensitivity diagnostics evaluated at `(r2_dz, r2_yz_dx)`.
    pub sensitivity: CinelliHazlettResult,
}

fn robustness_value_from_f(f_val: f64) -> f64 {
    if f_val <= 0.0 {
        return 0.0;
    }
    let f2 = f_val * f_val;
    0.5 * ((f2 * f2 + 4.0 * f2).sqrt() - f2)
}

/// Exact Cinelli & Hazlett (2020) omitted variable bias sensitivity analysis.
///
/// Computes exact $R^2_{Y \sim D \mid X}$, Robustness Values $RV_q$ and $RV_{q,\alpha}$,
/// worst-case bias, adjusted estimate, adjusted standard error, adjusted $t$-statistic,
/// and adjusted two-sided $p$-value for hypothetical confounder strengths
/// `(r2_dz, r2_yz_dx)`.
///
/// # Errors
///
/// Returns [`SoError`] if `se <= 0`, `df <= 1`, `r2_dz` or `r2_yz_dx` lies outside `[0, 1)`,
/// `q <= 0`, or `alpha` lies outside `(0, 1)`.
pub fn cinelli_hazlett_sensitivity(
    estimate: f64,
    se: f64,
    df: f64,
    r2_dz: f64,
    r2_yz_dx: f64,
    q: f64,
    alpha: f64,
) -> SoResult<CinelliHazlettResult> {
    if !estimate.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "estimate".to_owned(),
            index: 0,
        });
    }
    validate_positive("se", se)?;
    validate_positive("df", df)?;
    if df <= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "cinelli_hazlett_sensitivity requires df > 1.0 (for adjusted df - 1), got {df}"
        )));
    }
    validate_non_negative("r2_dz", r2_dz)?;
    validate_non_negative("r2_yz_dx", r2_yz_dx)?;
    if r2_dz >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "r2_dz must lie strictly in [0, 1), got {r2_dz}"
        )));
    }
    if r2_yz_dx >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "r2_yz_dx must lie strictly in [0, 1), got {r2_yz_dx}"
        )));
    }
    validate_positive("q", q)?;
    validate_alpha("cinelli_hazlett_sensitivity", alpha)?;

    let t_stat = estimate / se;
    let t2 = t_stat * t_stat;
    let partial_r2_yd_x = t2 / (t2 + df);

    let f_yd_x = t_stat.abs() / df.sqrt();
    let f_q = q * f_yd_x;
    let rv_q = robustness_value_from_f(f_q);

    let df_adj = df - 1.0;
    let t_crit = student_t_crit(alpha, df_adj)?;
    let f_q_alpha = f_q - t_crit / df_adj.sqrt();
    let rv_q_alpha = robustness_value_from_f(f_q_alpha);

    let bias_magnitude = se * df.sqrt() * ((r2_yz_dx * r2_dz) / (1.0 - r2_dz)).sqrt();
    let sign = if estimate >= 0.0 { 1.0 } else { -1.0 };
    let adjusted_estimate = estimate - sign * bias_magnitude;
    let adjusted_se = se * (((1.0 - r2_yz_dx) / (1.0 - r2_dz)) * (df / df_adj)).sqrt();
    let adjusted_t_stat = adjusted_estimate / adjusted_se;
    let adjusted_p_value = student_t_two_sided_p(adjusted_t_stat, df_adj)?;

    Ok(CinelliHazlettResult {
        estimate,
        se,
        df,
        t_stat,
        partial_r2_yd_x,
        rv_q,
        rv_q_alpha,
        q,
        alpha,
        r2_dz,
        r2_yz_dx,
        bias_magnitude,
        adjusted_estimate,
        adjusted_se,
        adjusted_t_stat,
        adjusted_p_value,
    })
}

impl CinelliHazlettResult {
    /// Benchmark an unobserved confounder $Z$ that is `k_d` times as strong as an observed
    /// benchmark covariate $X_j$ in explaining treatment (given $R^2_{D \sim X_j \mid X_{-j}}$ =
    /// `r2_dxj`) and `k_y` times as strong in explaining the outcome (given
    /// $R^2_{Y \sim X_j \mid D, X_{-j}}$ = `r2_yxj_d`), using Cinelli & Hazlett (2020) Theorem 2.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if partial $R^2$ values or multipliers are out of domain or imply
    /// an infeasible confounder ($R^2_{D \sim Z \mid X} \ge 1$).
    pub fn benchmark_confounder(
        &self,
        r2_dxj: f64,
        r2_yxj_d: f64,
        k_d: f64,
        k_y: f64,
    ) -> SoResult<BenchmarkConfounderResult> {
        benchmark_confounder_from_stats(
            self.estimate,
            self.se,
            self.df,
            r2_dxj,
            r2_yxj_d,
            k_d,
            k_y,
            self.q,
            self.alpha,
        )
    }
}

/// Standalone Cinelli & Hazlett (2020) Theorem 2 covariate benchmarking helper.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or infeasible benchmark multipliers.
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit Cinelli-Hazlett Theorem 2 benchmarking parameters"
)]
pub fn benchmark_confounder_from_stats(
    estimate: f64,
    se: f64,
    df: f64,
    r2_dxj: f64,
    r2_yxj_d: f64,
    k_d: f64,
    k_y: f64,
    q: f64,
    alpha: f64,
) -> SoResult<BenchmarkConfounderResult> {
    validate_non_negative("r2_dxj", r2_dxj)?;
    validate_non_negative("r2_yxj_d", r2_yxj_d)?;
    validate_non_negative("k_d", k_d)?;
    validate_non_negative("k_y", k_y)?;
    if r2_dxj >= 1.0 || r2_yxj_d >= 1.0 {
        return Err(SoError::InvalidInput(
            "benchmark partial R^2 values must lie strictly in [0, 1)".to_owned(),
        ));
    }

    let r2_dz = k_d * r2_dxj / (1.0 - r2_dxj);
    if r2_dz >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "benchmark k_d = {k_d} with r2_dxj = {r2_dxj} implies infeasible r2_dz = {r2_dz} >= 1"
        )));
    }
    let r2_dz_uncond = k_d * r2_dxj;
    if r2_dz_uncond >= 1.0 {
        return Err(SoError::InvalidInput(format!(
            "benchmark k_d * r2_dxj = {r2_dz_uncond} >= 1 is infeasible"
        )));
    }

    // Exact partial correlation induced by conditioning on collider D:
    // rho = |cor(Z, X_j | D, X_{-j})|.
    let rho_sq = (r2_dz_uncond * r2_dxj) / ((1.0 - r2_dz_uncond) * (1.0 - r2_dxj));
    if rho_sq >= 1.0 {
        return Err(SoError::InvalidInput(
            "benchmark implies degenerate confounder-covariate correlation >= 1".to_owned(),
        ));
    }
    let rho = rho_sq.max(0.0).sqrt();
    let eta = (k_y.sqrt() + rho) / (1.0 - rho_sq).sqrt();
    let f2_yxj = r2_yxj_d / (1.0 - r2_yxj_d);
    let r2_yz_dx = (eta * eta * f2_yxj).min(1.0 - 1e-12);

    let sensitivity = cinelli_hazlett_sensitivity(estimate, se, df, r2_dz, r2_yz_dx, q, alpha)?;
    Ok(BenchmarkConfounderResult {
        r2_dz,
        r2_yz_dx,
        k_d,
        k_y,
        sensitivity,
    })
}
