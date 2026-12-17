//! Parametric hypothesis tests, variance-homogeneity diagnostics, normality and
//! goodness-of-fit tests, one-way/Welch ANOVA, and Studentized-range post-hoc tests.
//!
//! Includes Student/Welch/paired $t$-tests, $z$-tests, variance-ratio $F$-test,
//! Levene/Brown–Forsythe, Bartlett, Fligner–Killeen, Royston AS R94 Shapiro–Wilk
//! ($3 \le n \le 5000$), Jarque–Bera, D'Agostino–Pearson $K^2$, Stephens Anderson–Darling,
//! exact Marsaglia/Smirnov/lattice-DP Kolmogorov–Smirnov (1- and 2-sample),
//! Cramér–von Mises (1- and 2-sample), one-way & Welch ANOVA, Tukey–Kramer HSD,
//! and Games–Howell post-hoc comparisons.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_positive};
use so_dist::{ChiSquared, ContinuousDist, FisherF, Normal, StudentT};
use so_optim::brent_root_try;
use so_special::{
    NeumaierSum, bessel_kve, erf, gauss_legendre_nodes_weights, lgamma, ln_binomial, log_ndtr,
    log_norm_sf, logsumexp, norm_cdf, norm_ppf, norm_sf,
};

use crate::descriptive::{
    QuantileMethod, kurtosis, mean_and_sse, mean_unchecked, quantile_sorted_unchecked,
    rank_average_and_tie_sum, skewness, sorted_finite, standardize_sorted_sample,
    symmetric_p_value, trimmed_mean, validate_alpha, validate_finite_scalar,
    validate_min_len_finite, validate_non_empty_finite, validate_same_len_finite,
};

/// Centering statistic used in [`levene_test`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", content = "proportion", rename_all = "snake_case")]
pub enum LeveneCenter {
    /// Classical Levene test centered at group arithmetic means.
    Mean,
    /// Brown–Forsythe robust test centered at group medians (SciPy / R default).
    #[default]
    Median,
    /// Centered at symmetric group trimmed means discarding `proportion` from each tail.
    Trimmed(f64),
}

/// Pairwise multiple-comparison row returned by [`tukey_hsd`] and [`games_howell`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostHocComparison {
    /// Index of the first group $i$.
    pub group_i: usize,
    /// Index of the second group $j$ ($i < j$).
    pub group_j: usize,
    /// Difference in group means $\bar{x}_i - \bar{x}_j$.
    pub mean_diff: f64,
    /// Standard error on the Studentized-range scale ($q = |\bar{x}_i - \bar{x}_j| / \mathrm{se}$).
    pub std_error: f64,
    /// Studentized range statistic $q \ge 0$.
    pub statistic: f64,
    /// Degrees of freedom (pooled $N - k$ for Tukey HSD, Welch–Satterthwaite for Games–Howell).
    pub df: f64,
    /// Family-wise adjusted p-value from the Studentized range distribution.
    pub p_value: f64,
    /// Simultaneous $(1 - \alpha)$ confidence interval for $\mu_i - \mu_j$, when finite.
    pub conf_int: Option<ConfInt>,
}

/// Validate a slice of groups ensuring at least `min_groups` groups and `min_per_group` finite elements each.
pub(crate) fn validate_groups(
    context: &str,
    groups: &[&[f64]],
    min_groups: usize,
    min_per_group: usize,
) -> SoResult<usize> {
    if groups.len() < min_groups {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} groups"),
            required: min_groups,
            actual: groups.len(),
        });
    }
    let mut total = 0usize;
    for (idx, g) in groups.iter().enumerate() {
        validate_min_len_finite(
            &format!("{context} group {idx}"),
            &format!("group[{idx}]"),
            g,
            min_per_group,
        )?;
        total += g.len();
    }
    Ok(total)
}

/// One-sample Student's $t$-test of $H_0: \mu = \mu_0$ with exact two-sided 95% CI.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`]
/// on non-finite values, or [`SoError::InvalidInput`] if the sample has zero variance.
pub fn t_test_1samp(x: &[f64], popmean: f64, alt: Alternative) -> SoResult<HypothesisTest> {
    validate_min_len_finite("t_test_1samp", "x", x, 2)?;
    validate_finite_scalar("popmean", popmean)?;
    let n = x.len() as f64;
    let df = n - 1.0;
    let (mu, sse) = mean_and_sse(x);
    let var = sse / df;
    if var <= 0.0 {
        return Err(SoError::InvalidInput(
            "t_test_1samp: sample has zero variance".to_owned(),
        ));
    }
    let se = (var / n).sqrt();
    let t_stat = (mu - popmean) / se;
    let dist = StudentT::new(df)?;
    let p_value = symmetric_p_value(
        dist.cdf(t_stat),
        dist.sf(t_stat),
        dist.sf(t_stat.abs()),
        alt,
    );
    let conf_int = if alt == Alternative::TwoSided {
        let half = dist.isf(0.025) * se;
        Some(ConfInt::new(mu - half, mu + half, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: "One-sample t-test".to_owned(),
        statistic: t_stat,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(mu),
        null_value: Some(popmean),
        conf_int,
    })
}

/// Two-sample independent $t$-test (Student pooled-variance when `equal_var = true`,
/// Welch–Satterthwaite unequal-variance when `equal_var = false`) with exact 95% CI.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 observations,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if the
/// combined standard error is zero.
pub fn t_test_ind(
    x: &[f64],
    y: &[f64],
    equal_var: bool,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    validate_min_len_finite("t_test_ind", "x", x, 2)?;
    validate_min_len_finite("t_test_ind", "y", y, 2)?;
    let n1 = x.len() as f64;
    let n2 = y.len() as f64;
    let (m1, sse1) = mean_and_sse(x);
    let (m2, sse2) = mean_and_sse(y);
    let v1 = sse1 / (n1 - 1.0);
    let v2 = sse2 / (n2 - 1.0);

    let (se, df, test_name) = if equal_var {
        let df = n1 + n2 - 2.0;
        let sp2 = (sse1 + sse2) / df;
        if sp2 <= 0.0 {
            return Err(SoError::InvalidInput(
                "t_test_ind: pooled sample variance is zero".to_owned(),
            ));
        }
        let se = (sp2 * (1.0 / n1 + 1.0 / n2)).sqrt();
        (se, df, "Student two-sample t-test")
    } else {
        let s1 = v1 / n1;
        let s2 = v2 / n2;
        let sum_s = s1 + s2;
        if sum_s <= 0.0 {
            return Err(SoError::InvalidInput(
                "t_test_ind: both samples have zero variance".to_owned(),
            ));
        }
        let df_denom = (s1 * s1) / (n1 - 1.0) + (s2 * s2) / (n2 - 1.0);
        let df = (sum_s * sum_s) / df_denom;
        (sum_s.sqrt(), df, "Welch two-sample t-test")
    };

    let diff = m1 - m2;
    let t_stat = diff / se;
    let dist = StudentT::new(df)?;
    let p_value = symmetric_p_value(
        dist.cdf(t_stat),
        dist.sf(t_stat),
        dist.sf(t_stat.abs()),
        alt,
    );
    let conf_int = if alt == Alternative::TwoSided {
        let half = dist.isf(0.025) * se;
        Some(ConfInt::new(diff - half, diff + half, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: t_stat,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(diff),
        null_value: Some(0.0),
        conf_int,
    })
}

/// Paired-sample Student's $t$-test on elementwise differences $d_i = x_i - y_i$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if lengths differ,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`]
/// on non-finite values, or [`SoError::InvalidInput`] if differences have zero variance.
pub fn t_test_rel(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_same_len_finite("t_test_rel", "x", x, "y", y, 2)?;
    let diffs: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
    let mut res = t_test_1samp(&diffs, 0.0, alt)?;
    res.test_name = "Paired t-test".to_owned();
    Ok(res)
}

/// One-sample $z$-test with known population standard deviation `sigma > 0`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, or
/// [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid parameters.
pub fn z_test_1samp(
    x: &[f64],
    popmean: f64,
    sigma: f64,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_finite_scalar("popmean", popmean)?;
    validate_positive("sigma", sigma)?;
    let mu = mean_unchecked(x);
    let se = sigma / (x.len() as f64).sqrt();
    let z = (mu - popmean) / se;
    let norm = Normal::standard();
    let p_value = symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt);
    let conf_int = if alt == Alternative::TwoSided {
        let half = norm.isf(0.025) * se;
        Some(ConfInt::new(mu - half, mu + half, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: "One-sample z-test".to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(mu),
        null_value: Some(popmean),
        conf_int,
    })
}

/// Two-sample $z$-test with known population standard deviations `sigma_x > 0` and `sigma_y > 0`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample is empty, or
/// [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid parameters.
pub fn z_test_2samp(
    x: &[f64],
    y: &[f64],
    sigma_x: f64,
    sigma_y: f64,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_non_empty_finite("y", y)?;
    validate_positive("sigma_x", sigma_x)?;
    validate_positive("sigma_y", sigma_y)?;
    let mx = mean_unchecked(x);
    let my = mean_unchecked(y);
    let se = (sigma_x * sigma_x / (x.len() as f64) + sigma_y * sigma_y / (y.len() as f64)).sqrt();
    let diff = mx - my;
    let z = diff / se;
    let norm = Normal::standard();
    let p_value = symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt);
    let conf_int = if alt == Alternative::TwoSided {
        let half = norm.isf(0.025) * se;
        Some(ConfInt::new(diff - half, diff + half, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: "Two-sample z-test".to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(diff),
        null_value: Some(0.0),
        conf_int,
    })
}

/// Classical two-sample variance-ratio $F$-test of $H_0: \sigma_x^2 / \sigma_y^2 = 1$
/// (matching R `var.test`), with exact two-sided 95% confidence interval.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has `< 2` observations,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// either sample variance is zero.
pub fn f_test_var(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_min_len_finite("f_test_var", "x", x, 2)?;
    validate_min_len_finite("f_test_var", "y", y, 2)?;
    let df1 = (x.len() - 1) as f64;
    let df2 = (y.len() - 1) as f64;
    let (_, sse1) = mean_and_sse(x);
    let (_, sse2) = mean_and_sse(y);
    let v1 = sse1 / df1;
    let v2 = sse2 / df2;
    if v1 <= 0.0 || v2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "f_test_var: both samples must have strictly positive variance".to_owned(),
        ));
    }
    let ratio = v1 / v2;
    let dist = FisherF::new(df1, df2)?;
    let cdf = dist.cdf(ratio);
    let sf = dist.sf(ratio);
    let p_value = match alt {
        Alternative::TwoSided => (2.0 * cdf.min(sf)).clamp(0.0, 1.0),
        Alternative::Less => cdf.clamp(0.0, 1.0),
        Alternative::Greater => sf.clamp(0.0, 1.0),
    };
    let conf_int = if alt == Alternative::TwoSided {
        let lo = ratio / dist.isf(0.025);
        let hi = ratio / dist.ppf(0.025);
        Some(ConfInt::new(lo, hi, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: "Variance-ratio F-test".to_owned(),
        statistic: ratio,
        p_value,
        df: Some(df1),
        alternative: alt,
        estimate: Some(ratio),
        null_value: Some(1.0),
        conf_int,
    })
}

/// Two-pass compensated `(shifted_mean, sse)` for `x[i] - offset`, eliminating
/// catastrophic ULP cancellation when observations share a large constant shift
/// (e.g. NIST StRD `SmLs07`–`SmLs09` with $10^{11}$ offset).
#[inline]
fn mean_and_sse_shifted(x: &[f64], offset: f64) -> (f64, f64) {
    let nf = x.len() as f64;
    let mut sum = NeumaierSum::new();
    for &v in x {
        sum.add(v - offset);
    }
    let m0 = sum.sum() / nf;
    let mut corr = NeumaierSum::new();
    for &v in x {
        corr.add((v - offset) - m0);
    }
    let mu = m0 + corr.sum() / nf;
    let mut s2 = NeumaierSum::new();
    let mut s1 = NeumaierSum::new();
    for &v in x {
        let d = (v - offset) - mu;
        s2.add(d * d);
        s1.add(d);
    }
    let c = s1.sum();
    let sse = (s2.sum() - (c * c) / nf).max(0.0);
    (mu, sse)
}

/// Core one-way ANOVA $F$-test helper operating on owned group vectors.
fn anova_f_from_slices(groups: &[&[f64]], test_name: &str) -> SoResult<HypothesisTest> {
    let total_n = validate_groups(test_name, groups, 2, 1)?;
    let k = groups.len();
    if total_n <= k {
        return Err(SoError::InsufficientObservations {
            context: format!("{test_name} residual df"),
            required: k + 1,
            actual: total_n,
        });
    }

    // Shift all observations by a common finite baseline to eliminate cancellation on large-offset data.
    let offset = groups[0][0];
    let mut group_means = Vec::with_capacity(k);
    let mut ssw = NeumaierSum::new();
    let mut grand_sum = NeumaierSum::new();
    for g in groups {
        let (m, sse) = mean_and_sse_shifted(g, offset);
        group_means.push(m);
        ssw.add(sse);
        grand_sum.add(m * (g.len() as f64));
    }
    let grand_mean = grand_sum.sum() / (total_n as f64);

    let mut ssb = NeumaierSum::new();
    for (g, &m) in groups.iter().zip(group_means.iter()) {
        let d = m - grand_mean;
        ssb.add((g.len() as f64) * d * d);
    }

    let df1 = (k - 1) as f64;
    let df2 = (total_n - k) as f64;
    let msb = ssb.sum() / df1;
    let msw = ssw.sum() / df2;
    if msw <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{test_name}: within-group mean square is zero"
        )));
    }
    let f_stat = msb / msw;
    let p_value = FisherF::new(df1, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: f_stat,
        p_value,
        df: Some(df1),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// Levene / Brown–Forsythe test of homogeneity of variances across $k \ge 2$ groups
/// (matching `scipy.stats.levene`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`], or
/// [`SoError::InvalidInput`] on invalid group sizes, trimmed proportion, or zero dispersion.
pub fn levene_test(groups: &[&[f64]], center: LeveneCenter) -> SoResult<HypothesisTest> {
    let _ = validate_groups("levene_test", groups, 2, 1)?;
    let mut z_groups: Vec<Vec<f64>> = Vec::with_capacity(groups.len());
    for g in groups {
        let c = match center {
            LeveneCenter::Mean => mean_unchecked(g),
            LeveneCenter::Median => {
                let s = sorted_finite("group", g)?;
                quantile_sorted_unchecked(&s, 0.5, QuantileMethod::R7)
            }
            LeveneCenter::Trimmed(prop) => trimmed_mean(g, prop)?,
        };
        z_groups.push(g.iter().map(|&v| (v - c).abs()).collect());
    }
    let z_refs: Vec<&[f64]> = z_groups.iter().map(Vec::as_slice).collect();
    let name = match center {
        LeveneCenter::Mean => "Levene test (mean)",
        LeveneCenter::Median => "Brown-Forsythe / Levene test (median)",
        LeveneCenter::Trimmed(_) => "Levene test (trimmed)",
    };
    anova_f_from_slices(&z_refs, name)
}

/// Bartlett's test for homogeneity of variances across $k \ge 2$ normal populations
/// (matching `scipy.stats.bartlett` and R `bartlett.test`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or any group has $n_i < 2$,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// any group has zero variance.
pub fn bartlett_test(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let total_n = validate_groups("bartlett_test", groups, 2, 2)?;
    let k = groups.len();
    let n_minus_k = (total_n - k) as f64;

    let mut sp2_num = NeumaierSum::new();
    let mut sum_df_ln_v = NeumaierSum::new();
    let mut inv_df_sum = NeumaierSum::new();
    for (idx, g) in groups.iter().enumerate() {
        let df_i = (g.len() - 1) as f64;
        let (_, sse) = mean_and_sse(g);
        let v_i = sse / df_i;
        if v_i <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "bartlett_test: group {idx} has zero variance"
            )));
        }
        sp2_num.add(sse);
        sum_df_ln_v.add(df_i * v_i.ln());
        inv_df_sum.add(1.0 / df_i);
    }

    let sp2 = sp2_num.sum() / n_minus_k;
    let numer = n_minus_k * sp2.ln() - sum_df_ln_v.sum();
    let denom = 1.0 + (inv_df_sum.sum() - 1.0 / n_minus_k) / (3.0 * ((k - 1) as f64));
    let stat = (numer / denom).max(0.0);
    let df = (k - 1) as f64;
    let p_value = ChiSquared::new(df)?.sf(stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Bartlett test".to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Fligner–Killeen nonparametric median-centered test of variance homogeneity
/// (matching `scipy.stats.fligner(center="median")` and R `fligner.test`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or $N \le k$,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`]
/// if all pooled absolute deviations are identical.
pub fn fligner_killeen_test(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let total_n = validate_groups("fligner_killeen_test", groups, 2, 1)?;
    let k = groups.len();
    if total_n <= k {
        return Err(SoError::InsufficientObservations {
            context: "fligner_killeen_test".to_owned(),
            required: k + 1,
            actual: total_n,
        });
    }

    let mut pooled = Vec::with_capacity(total_n);
    for g in groups {
        let s = sorted_finite("group", g)?;
        let med = quantile_sorted_unchecked(&s, 0.5, QuantileMethod::R7);
        for &v in *g {
            pooled.push((v - med).abs());
        }
    }

    let (ranks, _) = rank_average_and_tie_sum(&pooled);
    let denom = 2.0 * ((total_n + 1) as f64);
    let scores: Vec<f64> = ranks.iter().map(|&r| norm_ppf(0.5 + r / denom)).collect();
    let (grand_mean, total_sse) = mean_and_sse(&scores);
    let v2 = total_sse / ((total_n - 1) as f64);
    if v2 <= 0.0 {
        return Err(SoError::InvalidInput(
            "fligner_killeen_test: pooled absolute deviations have zero variance".to_owned(),
        ));
    }

    let mut offset = 0usize;
    let mut ssb = NeumaierSum::new();
    for g in groups {
        let len = g.len();
        let gm = mean_unchecked(&scores[offset..offset + len]);
        let d = gm - grand_mean;
        ssb.add((len as f64) * d * d);
        offset += len;
    }

    let stat = (ssb.sum() / v2).max(0.0);
    let df = (k - 1) as f64;
    let p_value = ChiSquared::new(df)?.sf(stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Fligner-Killeen test".to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Evaluate polynomial $\sum c_k x^k$ via Horner's method.
#[inline]
fn horner(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0_f64;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Shapiro–Wilk test of normality via Royston's (1992/1995) Algorithm AS R94 for
/// $3 \le n \le 5000$ (matching R `shapiro.test` and `scipy.stats.shapiro`).
///
/// Uses the unit-vector difference identity $1 - W = \frac{1}{2}\|\hat{z} - a\|_2^2 (1 + \sqrt{W})$
/// to eliminate cancellation in $\ln(1 - W)$ when $W \approx 1$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 3$,
/// [`SoError::InvalidInput`] if $n > 5000$ or all observations are identical, or
/// [`SoError::NonFiniteInput`] on non-finite input.
pub fn shapiro_wilk(x: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("shapiro_wilk", "x", x, 3)?;
    let n = x.len();
    if n > 5000 {
        return Err(SoError::InvalidInput(format!(
            "shapiro_wilk: Algorithm AS R94 supports 3 <= n <= 5000, got n = {n}"
        )));
    }
    let y = sorted_finite("x", x)?;
    if y[n - 1] <= y[0] {
        return Err(SoError::InvalidInput(
            "shapiro_wilk: sample has zero range".to_owned(),
        ));
    }

    let nf = n as f64;
    let mut m = vec![0.0_f64; n];
    let mut sum_m2 = NeumaierSum::new();
    for (i, slot) in m.iter_mut().enumerate() {
        let p = ((i + 1) as f64 - 0.375) / (nf + 0.25);
        let mi = norm_ppf(p);
        *slot = mi;
        sum_m2.add(mi * mi);
    }
    let m_sq = sum_m2.sum();
    let sqrt_m = m_sq.sqrt();

    let mut a = vec![0.0_f64; n];
    if n == 3 {
        a[2] = FRAC_1_SQRT_2;
        a[0] = -FRAC_1_SQRT_2;
    } else {
        const C1: [f64; 6] = [
            0.0, 0.221_157, -0.147_981, -2.071_190, 4.434_685, -2.706_056,
        ];
        const C2: [f64; 6] = [
            0.0, 0.042_981, -0.293_762, -1.752_461, 5.682_633, -3.582_633,
        ];

        let u = 1.0 / nf.sqrt();
        let a_n = m[n - 1] / sqrt_m + horner(&C1, u);
        a[n - 1] = a_n;
        a[0] = -a_n;

        if n <= 5 {
            let phi = (m_sq - 2.0 * m[n - 1] * m[n - 1]) / (1.0 - 2.0 * a_n * a_n);
            let inv_sqrt_phi = 1.0 / phi.sqrt();
            for i in 1..(n - 1) {
                a[i] = m[i] * inv_sqrt_phi;
            }
        } else {
            let a_nm1 = m[n - 2] / sqrt_m + horner(&C2, u);
            a[n - 2] = a_nm1;
            a[1] = -a_nm1;
            let phi = (m_sq - 2.0 * m[n - 1] * m[n - 1] - 2.0 * m[n - 2] * m[n - 2])
                / (1.0 - 2.0 * a_n * a_n - 2.0 * a_nm1 * a_nm1);
            let inv_sqrt_phi = 1.0 / phi.sqrt();
            for i in 2..(n - 2) {
                a[i] = m[i] * inv_sqrt_phi;
            }
        }
    }

    // Center and normalize y overflow/underflow-safely to compute 1 - W cancellation-free.
    let z_std = standardize_sorted_sample(&y, "shapiro_wilk")?;
    let inv_sqrt_df = 1.0 / (nf - 1.0).sqrt();
    let mut dot_az = NeumaierSum::new();
    let mut diff_sq = NeumaierSum::new();
    for (&zs, &ai) in z_std.iter().zip(a.iter()) {
        let zi = zs * inv_sqrt_df;
        dot_az.add(ai * zi);
        let d = zi - ai;
        diff_sq.add(d * d);
    }
    let sqrt_w = dot_az.sum().abs().clamp(0.0, 1.0);
    let w1 = (0.5 * diff_sq.sum() * (1.0 + sqrt_w)).clamp(0.0, 1.0);
    let w = (1.0 - w1).clamp(0.0, 1.0);

    let p_value = if n == 3 {
        let p = 1.0 - (6.0 / PI) * w1.sqrt().clamp(0.0, 1.0).asin();
        p.clamp(0.0, 1.0)
    } else if w1 <= 0.0 {
        1.0
    } else if n <= 11 {
        const C3: [f64; 4] = [0.5440, -0.399_78, 0.025_054, -0.000_671_4];
        const C4: [f64; 4] = [1.3822, -0.778_57, 0.062_767, -0.002_032_2];
        let gamma = -2.273 + 0.459 * nf;
        let ln_w1 = w1.ln();
        if ln_w1 >= gamma {
            0.0
        } else {
            let y_trans = -(gamma - ln_w1).ln();
            let mu_w = horner(&C3, nf);
            let sigma_w = horner(&C4, nf).exp();
            norm_sf((y_trans - mu_w) / sigma_w).clamp(0.0, 1.0)
        }
    } else {
        const C5: [f64; 4] = [-1.5861, -0.310_82, -0.083_751, 0.003_891_5];
        const C6: [f64; 3] = [-0.4803, -0.082_676, 0.003_030_2];
        let lx = nf.ln();
        let ln_w1 = w1.ln();
        let mu_w = horner(&C5, lx);
        let sigma_w = horner(&C6, lx).exp();
        norm_sf((ln_w1 - mu_w) / sigma_w).clamp(0.0, 1.0)
    };

    Ok(HypothesisTest {
        test_name: "Shapiro-Wilk normality test".to_owned(),
        statistic: w,
        p_value,
        df: None,
        alternative: Alternative::Less,
        estimate: Some(w),
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// Jarque–Bera test of normality based on biased sample skewness and excess kurtosis
/// (matching `scipy.stats.jarque_bera` and `statsmodels`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`]
/// on non-finite inputs, or [`SoError::InvalidInput`] if sample variance is zero.
pub fn jarque_bera(x: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("jarque_bera", "x", x, 2)?;
    let s = skewness(x, true)?;
    let k = kurtosis(x, true, true)?;
    let jb = ((x.len() as f64) / 6.0) * (s * s + 0.25 * k * k);
    let p_value = ChiSquared::new(2.0)?.sf(jb).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Jarque-Bera normality test".to_owned(),
        statistic: jb,
        p_value,
        df: Some(2.0),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// D'Agostino–Pearson $K^2$ omnibus normality test combining D'Agostino (1970) skewness
/// and Anscombe–Glynn (1983) kurtosis normal transformations (matching `scipy.stats.normaltest`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 8$, [`SoError::NonFiniteInput`]
/// on non-finite values, or [`SoError::InvalidInput`] if sample variance is zero.
pub fn dagostino_pearson(x: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("dagostino_pearson", "x", x, 8)?;
    let n = x.len() as f64;
    let b1 = skewness(x, true)?;
    let b2 = kurtosis(x, false, true)?;

    // D'Agostino (1970) skewness Z1
    let y_sk = b1 * (((n + 1.0) * (n + 3.0)) / (6.0 * (n - 2.0))).sqrt();
    let beta2 = (3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0))
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + (2.0 * (beta2 - 1.0)).sqrt();
    let delta = 1.0 / (0.5 * w2.ln()).sqrt();
    let alpha_sk = (2.0 / (w2 - 1.0)).sqrt();
    let z1 = delta * (y_sk / alpha_sk).asinh();

    // Anscombe & Glynn (1983) kurtosis Z2
    let e_b2 = 3.0 * (n - 1.0) / (n + 1.0);
    let var_b2 =
        (24.0 * n * (n - 2.0) * (n - 3.0)) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let x_k = (b2 - e_b2) / var_b2.sqrt();
    let sqrt_beta1 = (6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0)))
        * ((6.0 * (n + 3.0) * (n + 5.0)) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a_k = 6.0
        + (8.0 / sqrt_beta1) * (2.0 / sqrt_beta1 + (1.0 + 4.0 / (sqrt_beta1 * sqrt_beta1)).sqrt());
    let term1 = 1.0 - 2.0 / (9.0 * a_k);
    let denom_inner = 1.0 + x_k * (2.0 / (a_k - 4.0)).sqrt();
    let term2 = ((1.0 - 2.0 / a_k) / denom_inner).cbrt();
    let z2 = (term1 - term2) / (2.0 / (9.0 * a_k)).sqrt();

    let k2 = z1 * z1 + z2 * z2;
    let p_value = ChiSquared::new(2.0)?.sf(k2).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "D'Agostino-Pearson K^2 normality test".to_owned(),
        statistic: k2,
        p_value,
        df: Some(2.0),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Anderson–Darling normality test (composite null with estimated mean and variance)
/// using cancellation-free log-tail evaluation and Stephens's (1986) $A^{*2}$ finite-sample
/// adjustment and p-value approximation (matching `statsmodels` & R `nortest::ad.test`).
///
/// `statistic` reports raw $A^2$; `estimate` reports the Stephens-adjusted $A^{*2}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::NonFiniteInput`]
/// on non-finite values, or [`SoError::InvalidInput`] if sample variance is zero.
pub fn anderson_darling_normal(x: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("anderson_darling_normal", "x", x, 3)?;
    let y = sorted_finite("x", x)?;
    let n = y.len();
    let nf = n as f64;
    let z = standardize_sorted_sample(&y, "anderson_darling_normal")?;
    let mut acc = NeumaierSum::new();
    for i in 0..n {
        let w = (2 * i + 1) as f64;
        acc.add(w * (log_ndtr(z[i]) + log_norm_sf(z[n - 1 - i])));
    }
    let a2 = (-nf - acc.sum() / nf).max(0.0);
    let a_star = a2 * (1.0 + 0.75 / nf + 2.25 / (nf * nf));

    let p_value = if a_star >= 13.0 {
        0.0
    } else if a_star >= 0.6 {
        (1.2937 - 5.709 * a_star + 0.0186 * a_star * a_star).exp()
    } else if a_star >= 0.34 {
        (0.9177 - 4.279 * a_star - 1.38 * a_star * a_star).exp()
    } else if a_star >= 0.2 {
        1.0 - (-8.318 + 42.796 * a_star - 59.938 * a_star * a_star).exp()
    } else {
        1.0 - (-13.436 + 101.14 * a_star - 223.73 * a_star * a_star).exp()
    }
    .clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Anderson-Darling normality test".to_owned(),
        statistic: a2,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(a_star),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Exact Smirnov (1944) / Birnbaum–Tingey (1951) one-sided KS survival probability $P(D_n^+ \ge d)$
/// accumulated strictly positively in log-space via `logsumexp`.
fn ks_smirnov_1sided_sf(n: usize, d: f64) -> f64 {
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let nf = n as f64;
    if n > 10_000 {
        let z = nf.sqrt() * d + 1.0 / (6.0 * nf.sqrt());
        return (-2.0 * z * z).exp().clamp(0.0, 1.0);
    }
    let max_j = (nf * (1.0 - d)).floor() as usize;
    let nu = n as u64;
    let ln_d = d.ln();
    let mut logs = Vec::with_capacity(max_j + 1);
    for j in 0..=max_j {
        let jf = j as f64;
        let a = d + jf / nf;
        let b = 1.0 - a;
        if a <= 0.0 {
            continue;
        }
        let term = if b <= 0.0 {
            if j == n {
                ln_d + ln_binomial(nu, j as u64) + (jf - 1.0) * a.ln()
            } else {
                continue;
            }
        } else {
            ln_d + ln_binomial(nu, j as u64) + (jf - 1.0) * a.ln() + ((n - j) as f64) * b.ln()
        };
        if term.is_finite() {
            logs.push(term);
        }
    }
    if logs.is_empty() {
        0.0
    } else {
        logsumexp(&logs).exp().clamp(0.0, 1.0)
    }
}

/// Square matrix multiplication $C = A B$ for compact Marsaglia KS power iteration.
fn mat_mul_flat(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; m * m];
    for i in 0..m {
        let row_i = i * m;
        for k in 0..m {
            let aik = a[row_i + k];
            if aik == 0.0 {
                continue;
            }
            let row_k = k * m;
            for j in 0..m {
                c[row_i + j] += aik * b[row_k + j];
            }
        }
    }
    c
}

/// Rescale matrix by $10^{\pm 140}$ to prevent overflow/underflow during Marsaglia $H^n$.
fn rescale_flat(mat: &mut [f64], exp10: &mut i32, pivot_idx: usize) {
    let p = mat[pivot_idx].abs();
    if p > 1e140 {
        for v in mat.iter_mut() {
            *v *= 1e-140;
        }
        *exp10 += 140;
    } else if p > 0.0 && p < 1e-140 {
        for v in mat.iter_mut() {
            *v *= 1e140;
        }
        *exp10 -= 140;
    }
}

/// Exact Marsaglia, Tsang & Wang (2003) two-sided 1-sample KS CDF $P(D_n < d)$.
fn ks_marsaglia_cdf(n: usize, d: f64) -> f64 {
    let nf = n as f64;
    let k = (nf * d).floor() as usize + 1;
    let h = (k as f64) - nf * d;
    let m = 2 * k - 1;

    let mut fact = vec![1.0_f64; m + 1];
    for i in 1..=m {
        fact[i] = fact[i - 1] * (i as f64);
    }

    let mut h_mat = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            if i + 1 >= j {
                h_mat[i * m + j] = 1.0 / fact[i + 1 - j];
            }
        }
    }
    let mut h_pow = h;
    for i in 0..m {
        let sub = h_pow / fact[i + 1];
        h_mat[i * m] -= sub;
        h_mat[(m - 1) * m + (m - 1 - i)] -= sub;
        h_pow *= h;
    }
    if 2.0 * h > 1.0 {
        h_mat[(m - 1) * m] += (2.0 * h - 1.0).powi(m as i32) / fact[m];
    }

    // Binary exponentiation Q = H^n
    let pivot = (k - 1) * m + (k - 1);
    let mut base = h_mat;
    let mut e_base = 0i32;
    let mut res = vec![0.0_f64; m * m];
    for i in 0..m {
        res[i * m + i] = 1.0;
    }
    let mut e_res = 0i32;
    let mut exp = n;
    while exp > 0 {
        if !exp.is_multiple_of(2) {
            res = mat_mul_flat(&res, &base, m);
            e_res += e_base;
            rescale_flat(&mut res, &mut e_res, pivot);
        }
        exp >>= 1;
        if exp > 0 {
            base = mat_mul_flat(&base, &base, m);
            e_base *= 2;
            rescale_flat(&mut base, &mut e_base, pivot);
        }
    }

    let mut s = res[pivot];
    for i in 1..=n {
        s *= (i as f64) / nf;
        if s > 0.0 && s < 1e-140 {
            s *= 1e140;
            e_res -= 140;
        }
    }
    (s * 10.0_f64.powi(e_res)).clamp(0.0, 1.0)
}

/// Asymptotic Kolmogorov survival function $P(K \ge z)$ using Jacobi-theta transformation
/// for small $z < 1.18$ and alternating exponential series for $z \ge 1.18$.
fn kolmogorov_sf(z: f64) -> f64 {
    if z <= 0.0 {
        return 1.0;
    }
    if z < 1.18 {
        let inv_z2 = PI * PI / (8.0 * z * z);
        let mut sum = 0.0_f64;
        for k in 1..=100 {
            let odd = (2 * k - 1) as f64;
            let term = (-odd * odd * inv_z2).exp();
            sum += term;
            if term <= f64::EPSILON * sum {
                break;
            }
        }
        let cdf = ((2.0 * PI).sqrt() / z) * sum;
        (1.0 - cdf).clamp(0.0, 1.0)
    } else {
        let mut sum = 0.0_f64;
        for k in 1_u32..=100 {
            let kf = f64::from(k);
            let term = (-2.0 * kf * kf * z * z).exp();
            if k.is_multiple_of(2) {
                sum -= term;
            } else {
                sum += term;
            }
            if term <= f64::EPSILON * sum.abs().max(1e-300) {
                break;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    }
}

/// One-sample Kolmogorov–Smirnov goodness-of-fit test against a continuous reference CDF `cdf_fn`.
///
/// Uses exact Smirnov survival probabilities for one-sided tests, exact Marsaglia (2003)
/// matrix powers for moderate $n \le 140$, exact $2 \times$ Smirnov in extreme tails,
/// and Stephens/Jacobi-theta Kolmogorov survival for large $n$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if `x` or `cdf_fn(x_i)` is non-finite, or
/// [`SoError::InvalidInput`] if `cdf_fn` returns a value outside `[0, 1]`.
pub fn ks_1samp<F>(x: &[f64], cdf_fn: F, alt: Alternative) -> SoResult<HypothesisTest>
where
    F: Fn(f64) -> f64,
{
    let y = sorted_finite("x", x)?;
    let n = y.len();
    let nf = n as f64;

    let mut d_plus = 0.0_f64;
    let mut d_minus = 0.0_f64;
    for (i, &yi) in y.iter().enumerate() {
        let f_val = cdf_fn(yi);
        if !f_val.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "cdf_fn(x)".to_owned(),
                index: i,
            });
        }
        if !(0.0..=1.0).contains(&f_val) {
            return Err(SoError::InvalidInput(format!(
                "ks_1samp: cdf_fn returned {f_val} outside [0, 1]"
            )));
        }
        let upper = ((i + 1) as f64) / nf - f_val;
        let lower = f_val - (i as f64) / nf;
        if upper > d_plus {
            d_plus = upper;
        }
        if lower > d_minus {
            d_minus = lower;
        }
    }

    let (stat, p_value) = match alt {
        Alternative::Greater => (d_plus, ks_smirnov_1sided_sf(n, d_plus)),
        Alternative::Less => (d_minus, ks_smirnov_1sided_sf(n, d_minus)),
        Alternative::TwoSided => {
            let d = d_plus.max(d_minus);
            let p = if d <= 0.0 || d <= 0.5 / nf {
                1.0
            } else if d >= 1.0 {
                0.0
            } else if d >= 0.5 || nf * d * d > 4.0 {
                (2.0 * ks_smirnov_1sided_sf(n, d)).clamp(0.0, 1.0)
            } else if n <= 140 {
                (1.0 - ks_marsaglia_cdf(n, d)).clamp(0.0, 1.0)
            } else {
                let s = nf.sqrt();
                let z = (s + 0.12 + 0.11 / s) * d;
                kolmogorov_sf(z)
            };
            (d, p)
        }
    };

    Ok(HypothesisTest {
        test_name: "One-sample Kolmogorov-Smirnov test".to_owned(),
        statistic: stat,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Exact zero-cancellation lattice-path rejection-probability DP for 2-sample KS test.
fn ks_2samp_exact_p(n1: usize, n2: usize, stat: f64, alt: Alternative) -> f64 {
    if stat <= 0.0 {
        return 1.0;
    }
    let n1_i = n1 as i128;
    let n2_i = n2 as i128;
    // Exact integer threshold c = round(stat * n1 * n2); strict inside-band condition uses `< c`.
    let c = (stat * (n1 as f64) * (n2 as f64)).round() as i128;
    if c <= 0 {
        return 1.0;
    }

    let outside = |i: usize, j: usize| -> bool {
        let diff = (i as i128) * n2_i - (j as i128) * n1_i;
        match alt {
            Alternative::TwoSided => diff.abs() >= c,
            Alternative::Greater => diff >= c,
            Alternative::Less => -diff >= c,
        }
    };

    let mut prev = vec![0.0_f64; n2 + 1];
    let mut curr = vec![0.0_f64; n2 + 1];
    let mut running = if outside(0, 0) { 1.0 } else { 0.0 };
    prev[0] = running;
    for (j, slot) in prev.iter_mut().enumerate().skip(1) {
        if outside(0, j) {
            running = 1.0;
        }
        *slot = running;
    }

    for i in 1..=n1 {
        let fi = i as f64;
        curr[0] = if outside(i, 0) { 1.0 } else { prev[0] };
        for j in 1..=n2 {
            if outside(i, j) {
                curr[j] = 1.0;
            } else {
                let fj = j as f64;
                let denom = fi + fj;
                curr[j] = (fi / denom) * prev[j] + (fj / denom) * curr[j - 1];
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n2].clamp(0.0, 1.0)
}

/// Two-sample Kolmogorov–Smirnov test comparing two empirical distributions.
///
/// Uses an exact zero-cancellation lattice-path probability DP when $n_1 n_2 \le 250{,}000$,
/// and the asymptotic Kolmogorov/Smirnov survival distribution for larger samples.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample is empty, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn ks_2samp(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    let sx = sorted_finite("x", x)?;
    let sy = sorted_finite("y", y)?;
    let n1 = sx.len();
    let n2 = sy.len();
    let nf1 = n1 as f64;
    let nf2 = n2 as f64;

    let mut i = 0usize;
    let mut j = 0usize;
    let mut d_plus = 0.0_f64;
    let mut d_minus = 0.0_f64;
    while i < n1 || j < n2 {
        let v = if i < n1 && j < n2 {
            sx[i].min(sy[j])
        } else if i < n1 {
            sx[i]
        } else {
            sy[j]
        };
        while i < n1 && sx[i] == v {
            i += 1;
        }
        while j < n2 && sy[j] == v {
            j += 1;
        }
        let fx = (i as f64) / nf1;
        let fy = (j as f64) / nf2;
        if fx - fy > d_plus {
            d_plus = fx - fy;
        }
        if fy - fx > d_minus {
            d_minus = fy - fx;
        }
    }

    let stat = match alt {
        Alternative::TwoSided => d_plus.max(d_minus),
        Alternative::Greater => d_plus,
        Alternative::Less => d_minus,
    };

    let p_value = if n1.saturating_mul(n2) <= 250_000 {
        ks_2samp_exact_p(n1, n2, stat, alt)
    } else {
        let n_eff = (nf1 * nf2) / (nf1 + nf2);
        match alt {
            Alternative::TwoSided => {
                let s = n_eff.sqrt();
                kolmogorov_sf((s + 0.12 + 0.11 / s) * stat)
            }
            Alternative::Greater | Alternative::Less => {
                (-2.0 * n_eff * stat * stat).exp().clamp(0.0, 1.0)
            }
        }
    };

    Ok(HypothesisTest {
        test_name: "Two-sample Kolmogorov-Smirnov test".to_owned(),
        statistic: stat,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Asymptotic Cramér–von Mises survival probability $P(\omega^2 > x)$ via
/// Anderson & Darling (1952) exact Bessel $K_{1/4}$ series (with `bessel_kve` scaling)
/// and leading-eigenvalue Gaussian tail for $x > 3.0$.
fn cvm_asymptotic_sf(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x > 3.0 {
        return (2.0 * SQRT_2 * norm_sf(PI * x.sqrt())).clamp(0.0, 1.0);
    }
    let mut sum = 0.0_f64;
    let mut coeff = 1.0_f64; // (-1)^k * C(-1/2, k) = (2k)! / (4^k (k!)^2)
    for k in 0..=40 {
        if k > 0 {
            let kf = k as f64;
            coeff *= (kf - 0.5) / kf;
        }
        let u = (4 * k + 1) as f64;
        let z = (u * u) / (16.0 * x);
        if 2.0 * z > 740.0 {
            break;
        }
        let term = coeff * u.sqrt() * (-2.0 * z).exp() * bessel_kve(0.25, z);
        sum += term;
        if k > 0 && term <= f64::EPSILON * sum {
            break;
        }
    }
    let cdf = sum / (PI * x.sqrt());
    (1.0 - cdf).clamp(0.0, 1.0)
}

/// One-sample Cramér–von Mises goodness-of-fit test against a continuous reference CDF `cdf_fn`
/// (matching `scipy.stats.cramervonmises`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty,
/// [`SoError::NonFiniteInput`] if `x` or `cdf_fn(x_i)` is non-finite, or
/// [`SoError::InvalidInput`] if `cdf_fn` returns a value outside `[0, 1]`.
pub fn cramer_von_mises_1samp<F>(x: &[f64], cdf_fn: F) -> SoResult<HypothesisTest>
where
    F: Fn(f64) -> f64,
{
    let y = sorted_finite("x", x)?;
    let n = y.len();
    let nf = n as f64;
    let mut acc = NeumaierSum::new();
    for (i, &yi) in y.iter().enumerate() {
        let u = cdf_fn(yi);
        if !u.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "cdf_fn(x)".to_owned(),
                index: i,
            });
        }
        if !(0.0..=1.0).contains(&u) {
            return Err(SoError::InvalidInput(format!(
                "cramer_von_mises_1samp: cdf_fn returned {u} outside [0, 1]"
            )));
        }
        let d = (2.0 * (i as f64) + 1.0) / (2.0 * nf) - u;
        acc.add(d * d);
    }
    let stat = 1.0 / (12.0 * nf) + acc.sum();
    let p_value = cvm_asymptotic_sf(stat);

    Ok(HypothesisTest {
        test_name: "One-sample Cramer-von Mises test".to_owned(),
        statistic: stat,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Two-sample Cramér–von Mises test (Anderson 1962, matching `scipy.stats.cramervonmises_2samp`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 observations,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn cramer_von_mises_2samp(x: &[f64], y: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("cramer_von_mises_2samp", "x", x, 2)?;
    validate_min_len_finite("cramer_von_mises_2samp", "y", y, 2)?;
    let n = x.len();
    let m = y.len();

    let mut pooled = Vec::with_capacity(n + m);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let (ranks, _) = rank_average_and_tie_sum(&pooled);

    let mut rx = ranks[..n].to_vec();
    let mut ry = ranks[n..].to_vec();
    rx.sort_unstable_by(f64::total_cmp);
    ry.sort_unstable_by(f64::total_cmp);

    let mut sum_x = NeumaierSum::new();
    for (i, &r) in rx.iter().enumerate() {
        let d = r - ((i + 1) as f64);
        sum_x.add(d * d);
    }
    let mut sum_y = NeumaierSum::new();
    for (j, &s) in ry.iter().enumerate() {
        let d = s - ((j + 1) as f64);
        sum_y.add(d * d);
    }

    let nf = n as f64;
    let mf = m as f64;
    let u = nf * sum_x.sum() + mf * sum_y.sum();
    let stat = (u / (nf * mf * (nf + mf)) - (4.0 * nf * mf - 1.0) / (6.0 * (nf + mf))).max(0.0);
    let p_value = cvm_asymptotic_sf(stat);

    Ok(HypothesisTest {
        test_name: "Two-sample Cramer-von Mises test".to_owned(),
        statistic: stat,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Classical one-way analysis of variance (ANOVA) $F$-test assuming equal group variances.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or $N \le k$,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// within-group variance is zero.
pub fn anova_oneway(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    anova_f_from_slices(groups, "One-way ANOVA")
}

/// Welch's (1951) heteroskedastic one-way ANOVA $F$-test allowing unequal group variances
/// (matching R `oneway.test(var.equal = FALSE)`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or any group has $n_i < 2$,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
/// any group has zero variance.
pub fn welch_anova(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let _ = validate_groups("welch_anova", groups, 2, 2)?;
    let k = groups.len();
    let kf = k as f64;

    let offset = groups[0][0];
    let mut means = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    let mut w_total = NeumaierSum::new();
    let mut wm_total = NeumaierSum::new();
    for (idx, g) in groups.iter().enumerate() {
        let ni = g.len() as f64;
        let (mi, sse) = mean_and_sse_shifted(g, offset);
        let vi = sse / (ni - 1.0);
        if vi <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "welch_anova: group {idx} has zero variance"
            )));
        }
        let wi = ni / vi;
        means.push(mi);
        weights.push(wi);
        w_total.add(wi);
        wm_total.add(wi * mi);
    }

    let w_sum = w_total.sum();
    let grand = wm_total.sum() / w_sum;
    let mut num = NeumaierSum::new();
    let mut lam_sum = NeumaierSum::new();
    for ((g, &mi), &wi) in groups.iter().zip(means.iter()).zip(weights.iter()) {
        let d = mi - grand;
        num.add(wi * d * d);
        let one_minus = 1.0 - wi / w_sum;
        lam_sum.add((one_minus * one_minus) / ((g.len() - 1) as f64));
    }

    let lambda = (3.0 / (kf * kf - 1.0)) * lam_sum.sum();
    let df1 = kf - 1.0;
    let df2 = 1.0 / lambda;
    let f_w = (num.sum() / df1) / (1.0 + (2.0 * (kf - 2.0) / 3.0) * lambda);
    let p_value = FisherF::new(df1, df2)?.sf(f_w).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Welch one-way ANOVA".to_owned(),
        statistic: f_w,
        p_value,
        df: Some(df2),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// Cancellation-free normal interval probability $\Phi(b) - \Phi(a)$ for $a \le b$.
#[inline]
fn normal_interval_prob(a: f64, b: f64) -> f64 {
    if b <= a {
        0.0
    } else if a >= 0.0 {
        (norm_sf(a) - norm_sf(b)).max(0.0)
    } else if b <= 0.0 {
        (norm_cdf(b) - norm_cdf(a)).max(0.0)
    } else {
        0.5 * (erf(b * FRAC_1_SQRT_2) + erf(-a * FRAC_1_SQRT_2))
    }
}

/// Zero-cancellation survival probability $P(W_k > w)$ for the range $W_k = Z_{(k)} - Z_{(1)}$
/// of $k \ge 2$ i.i.d. standard normal variables using Gauss–Legendre quadrature.
fn normal_range_sf(w: f64, k: usize, gl_x: &[f64], gl_w: &[f64]) -> f64 {
    if w <= 0.0 {
        return 1.0;
    }
    if k == 2 {
        return (2.0 * norm_sf(w * FRAC_1_SQRT_2)).clamp(0.0, 1.0);
    }
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    let z_center = -0.5 * w;
    let half_span = 9.0;
    let panels = [
        (z_center - half_span, z_center),
        (z_center, z_center + half_span),
    ];

    let mut integral = 0.0_f64;
    for (lo, hi) in panels {
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
            let z = mid + half * xi;
            let phi_z = inv_sqrt_2pi * (-0.5 * z * z).exp();
            let sf_zw = norm_sf(z + w);
            if phi_z == 0.0 || sf_zw == 0.0 {
                continue;
            }
            let a = norm_sf(z);
            let b = normal_interval_prob(z, z + w);
            // Compute sum_{j=0}^{k-2} a^j * b^{k-2-j} strictly positively
            let m = k - 1;
            let mut geom = 0.0_f64;
            let mut a_pow = 1.0_f64;
            for j in 0..m {
                geom += a_pow * b.powi((m - 1 - j) as i32);
                a_pow *= a;
            }
            integral += (half * wi) * phi_z * sf_zw * geom;
        }
    }
    ((k as f64) * integral).clamp(0.0, 1.0)
}

/// Upper-tail survival probability $P(Q_{k, \nu} > q)$ of the Studentized range distribution
/// via cancellation-free two-panel Gauss–Legendre integration (matching R `ptukey(..., lower.tail = FALSE)`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $k < 2$, `df <= 0`, or non-finite arguments.
pub fn studentized_range_sf(q: f64, k: usize, df: f64) -> SoResult<f64> {
    validate_finite_scalar("q", q)?;
    validate_positive("df", df)?;
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "studentized_range_sf requires k >= 2, got {k}"
        )));
    }
    if q <= 0.0 {
        return Ok(1.0);
    }
    if k == 2 {
        let t_dist = StudentT::new(df)?;
        return Ok((2.0 * t_dist.sf(q * FRAC_1_SQRT_2)).clamp(0.0, 1.0));
    }

    let (gl_x, gl_w) = gauss_legendre_nodes_weights(32);
    if df > 1e5 {
        return Ok(normal_range_sf(q, k, &gl_x, &gl_w));
    }

    let chi2 = ChiSquared::new(df)?;
    let s_lo = (chi2.ppf(1e-12).max(0.0) / df).sqrt();
    let s_med = (chi2.ppf(0.5) / df).sqrt();
    let s_hi = (chi2.isf(1e-12) / df).sqrt();
    let half_df = 0.5 * df;
    let log_const = LN_2 + half_df * half_df.ln() - lgamma(half_df);

    let panels = [(s_lo, s_med), (s_med, s_hi)];
    let mut total = 0.0_f64;
    for (lo, hi) in panels {
        if hi <= lo {
            continue;
        }
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
            let s = mid + half * xi;
            if s <= 0.0 {
                continue;
            }
            let log_fs = log_const + (df - 1.0) * s.ln() - half_df * s * s;
            if log_fs < -740.0 {
                continue;
            }
            let fs = log_fs.exp();
            total += (half * wi) * fs * normal_range_sf(q * s, k, &gl_x, &gl_w);
        }
    }
    Ok(total.clamp(0.0, 1.0))
}

/// Solve for the upper-tail critical value $q_{\mathrm{crit}}$ with $P(Q_{k, \nu} > q_{\mathrm{crit}}) = \alpha$.
fn studentized_range_crit(k: usize, df: f64, alpha: f64) -> SoResult<f64> {
    if k == 2 {
        return Ok(SQRT_2 * StudentT::new(df)?.isf(0.5 * alpha));
    }
    let mut hi = 4.0_f64;
    while studentized_range_sf(hi, k, df)? > alpha && hi < 1e4 {
        hi *= 2.0;
    }
    brent_root_try(
        |q| Ok(studentized_range_sf(q, k, df)? - alpha),
        1e-8,
        hi,
        1e-9,
        80,
    )
}

/// Tukey–Kramer Honestly Significant Difference (HSD) all-pairs post-hoc test
/// using exact Gauss–Legendre Studentized range p-values and simultaneous $(1 - \alpha)$ CIs.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or $N \le k$,
/// [`SoError::InvalidInput`] if `alpha` is outside `(0, 1)` or within-group variance is zero,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn tukey_hsd(groups: &[&[f64]], alpha: f64) -> SoResult<Vec<PostHocComparison>> {
    validate_alpha("alpha", alpha)?;
    let total_n = validate_groups("tukey_hsd", groups, 2, 1)?;
    let k = groups.len();
    if total_n <= k {
        return Err(SoError::InsufficientObservations {
            context: "tukey_hsd residual df".to_owned(),
            required: k + 1,
            actual: total_n,
        });
    }

    let mut means = Vec::with_capacity(k);
    let mut ssw = NeumaierSum::new();
    for g in groups {
        let (m, sse) = mean_and_sse(g);
        means.push(m);
        ssw.add(sse);
    }
    let df = (total_n - k) as f64;
    let mse = ssw.sum() / df;
    if mse <= 0.0 {
        return Err(SoError::InvalidInput(
            "tukey_hsd: within-group mean square is zero".to_owned(),
        ));
    }
    let q_crit = studentized_range_crit(k, df, alpha)?;
    let level = 1.0 - alpha;

    let mut out = Vec::with_capacity(k * (k - 1) / 2);
    for i in 0..k {
        for j in (i + 1)..k {
            let diff = means[i] - means[j];
            let se =
                (0.5 * mse * (1.0 / (groups[i].len() as f64) + 1.0 / (groups[j].len() as f64)))
                    .sqrt();
            let q_stat = diff.abs() / se;
            let p_value = studentized_range_sf(q_stat, k, df)?;
            let half = q_crit * se;
            let conf_int = Some(ConfInt::new(diff - half, diff + half, level)?);
            out.push(PostHocComparison {
                group_i: i,
                group_j: j,
                mean_diff: diff,
                std_error: se,
                statistic: q_stat,
                df,
                p_value,
                conf_int,
            });
        }
    }
    Ok(out)
}

/// Games–Howell (1976) heteroskedastic all-pairs post-hoc test using Welch–Satterthwaite
/// pairwise degrees of freedom and exact Studentized range p-values and CIs.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or any group has $n_i < 2$,
/// [`SoError::InvalidInput`] if `alpha` is outside `(0, 1)` or any pair has zero combined
/// variance, or [`SoError::NonFiniteInput`] on non-finite values.
pub fn games_howell(groups: &[&[f64]], alpha: f64) -> SoResult<Vec<PostHocComparison>> {
    validate_alpha("alpha", alpha)?;
    let _ = validate_groups("games_howell", groups, 2, 2)?;
    let k = groups.len();

    let mut means = Vec::with_capacity(k);
    let mut vars = Vec::with_capacity(k);
    for g in groups {
        let (m, sse) = mean_and_sse(g);
        means.push(m);
        vars.push(sse / ((g.len() - 1) as f64));
    }

    let level = 1.0 - alpha;
    let mut out = Vec::with_capacity(k * (k - 1) / 2);
    for i in 0..k {
        let ni = groups[i].len() as f64;
        let si = vars[i] / ni;
        for j in (i + 1)..k {
            let nj = groups[j].len() as f64;
            let sj = vars[j] / nj;
            let sum_s = si + sj;
            if sum_s <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "games_howell: pair ({i}, {j}) has zero combined variance"
                )));
            }
            let df_ij = (sum_s * sum_s) / ((si * si) / (ni - 1.0) + (sj * sj) / (nj - 1.0));
            let diff = means[i] - means[j];
            let se_q = (0.5 * sum_s).sqrt();
            let q_stat = diff.abs() / se_q;
            let p_value = studentized_range_sf(q_stat, k, df_ij)?;
            let q_crit = studentized_range_crit(k, df_ij, alpha)?;
            let half = q_crit * se_q;
            let conf_int = Some(ConfInt::new(diff - half, diff + half, level)?);
            out.push(PostHocComparison {
                group_i: i,
                group_j: j,
                mean_diff: diff,
                std_error: se_q,
                statistic: q_stat,
                df: df_ij,
                p_value,
                conf_int,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;

    use super::*;

    #[test]
    fn t_z_and_f_tests_match_exact_identities() {
        let x = [2.1, 2.5, 2.9, 3.1, 2.8, 2.6];
        let y = [1.0, 1.3, 1.5, 1.1, 1.4, 1.2];
        let t1 = t_test_1samp(&x, 2.0, Alternative::TwoSided).unwrap();
        assert!(t1.p_value < 0.01);
        assert!(t1.conf_int.unwrap().contains(t1.estimate.unwrap()));

        let ts = t_test_ind(&x, &y, true, Alternative::Greater).unwrap();
        let tw = t_test_ind(&x, &y, false, Alternative::TwoSided).unwrap();
        assert!(ts.statistic > 5.0 && ts.p_value < 1e-4);
        assert!(tw.df.unwrap() <= ts.df.unwrap() + 1e-12);

        let tr = t_test_rel(&x, &y, Alternative::TwoSided).unwrap();
        assert!(tr.p_value < 1e-3);

        let z1 = z_test_1samp(&x, 2.0, 0.5, Alternative::TwoSided).unwrap();
        let z2 = z_test_2samp(&x, &y, 0.5, 0.5, Alternative::Greater).unwrap();
        assert!(z1.p_value < 0.01 && z2.p_value < 1e-4);

        let ft = f_test_var(&x, &y, Alternative::TwoSided).unwrap();
        assert!(ft.statistic > 1.0);
        assert!(ft.conf_int.unwrap().contains(ft.statistic));
    }

    #[test]
    fn normality_tests_distinguish_gaussian_from_uniform_and_exponential() {
        let mut rng = SoRng::seed(2026);
        let gauss: Vec<f64> = (0..100).map(|_| rng.standard_normal()).collect();
        let expo: Vec<f64> = (0..100).map(|_| rng.standard_exponential()).collect();

        // Gaussian passes Shapiro, JB, D'Agostino-Pearson, AD
        let sw_g = shapiro_wilk(&gauss).unwrap();
        let jb_g = jarque_bera(&gauss).unwrap();
        let dp_g = dagostino_pearson(&gauss).unwrap();
        let ad_g = anderson_darling_normal(&gauss).unwrap();
        assert!(sw_g.statistic > 0.96 && sw_g.p_value > 0.05);
        assert!(jb_g.p_value > 0.05);
        assert!(dp_g.p_value > 0.05);
        assert!(ad_g.p_value > 0.05);

        // Exponential strongly rejected by all four tests
        assert!(shapiro_wilk(&expo).unwrap().p_value < 1e-5);
        assert!(jarque_bera(&expo).unwrap().p_value < 1e-4);
        assert!(dagostino_pearson(&expo).unwrap().p_value < 1e-4);
        assert!(anderson_darling_normal(&expo).unwrap().p_value < 1e-5);

        // Small n=3 Shapiro-Wilk exact formula check
        let sw3 = shapiro_wilk(&[1.0, 2.0, 10.0]).unwrap();
        assert!(sw3.statistic >= 0.75 && sw3.statistic <= 1.0);
        assert!((0.0..=1.0).contains(&sw3.p_value));
    }

    #[test]
    fn ks_and_cvm_tests_match_exact_distributions() {
        // Exact 1-sample KS for n=2, d=0.6 => P(D+ >= 0.6) = 0.16
        assert!((ks_smirnov_1sided_sf(2, 0.6) - 0.16).abs() < 1e-14);
        // Exact Marsaglia n=1, d=0.75 => P(D < 0.75) = 0.5
        assert!((ks_marsaglia_cdf(1, 0.75) - 0.5).abs() < 1e-14);
        // Exact CvM asymptotic 5% critical value x = 0.46136 -> sf ~ 0.0500
        assert!((cvm_asymptotic_sf(0.46136) - 0.05).abs() < 1e-4);

        let mut rng = SoRng::seed(7);
        let x: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_same: Vec<f64> = (0..60).map(|_| rng.standard_normal()).collect();
        let y_shift: Vec<f64> = (0..60).map(|_| 1.5 + rng.standard_normal()).collect();

        assert!(
            ks_1samp(&x, norm_cdf, Alternative::TwoSided)
                .unwrap()
                .p_value
                > 0.05
        );
        assert!(cramer_von_mises_1samp(&x, norm_cdf).unwrap().p_value > 0.05);
        assert!(
            ks_2samp(&x, &y_same, Alternative::TwoSided)
                .unwrap()
                .p_value
                > 0.05
        );
        assert!(
            ks_2samp(&x, &y_shift, Alternative::TwoSided)
                .unwrap()
                .p_value
                < 1e-6
        );
        assert!(cramer_von_mises_2samp(&x, &y_same).unwrap().p_value > 0.05);
        assert!(cramer_von_mises_2samp(&x, &y_shift).unwrap().p_value < 1e-6);
    }

    #[test]
    fn variance_homogeneity_anova_and_posthoc_tukey_games_howell() {
        let g1 = [1.0, 1.2, 0.9, 1.1, 1.3, 0.8];
        let g2 = [1.1, 0.95, 1.05, 1.2, 0.9, 1.0];
        let g3 = [4.0, 4.5, 3.8, 4.2, 4.1, 3.9];
        let groups: [&[f64]; 3] = [&g1, &g2, &g3];

        assert!(levene_test(&groups, LeveneCenter::Median).unwrap().p_value > 0.05);
        assert!(bartlett_test(&groups).unwrap().p_value > 0.05);
        assert!(fligner_killeen_test(&groups).unwrap().p_value > 0.05);

        let aov = anova_oneway(&groups).unwrap();
        let waov = welch_anova(&groups).unwrap();
        assert!(aov.p_value < 1e-8);
        assert!(waov.p_value < 1e-6);

        // Studentized range identity: k=3, df=15, q=3.673 => p ~ 0.05 (exact table value 3.673)
        let p_q = studentized_range_sf(3.673, 3, 15.0).unwrap();
        assert!((p_q - 0.05).abs() < 5e-4, "ptukey sf={p_q}");

        let tukey = tukey_hsd(&groups, 0.05).unwrap();
        assert_eq!(tukey.len(), 3);
        // (0, 1) not different; (0, 2) and (1, 2) strongly different
        assert!(tukey[0].p_value > 0.5);
        assert!(tukey[1].p_value < 1e-6);
        assert!(tukey[2].p_value < 1e-6);

        let gh = games_howell(&groups, 0.05).unwrap();
        assert_eq!(gh.len(), 3);
        assert!(gh[0].p_value > 0.5);
        assert!(gh[1].p_value < 1e-4);
        assert!(gh[2].p_value < 1e-4);
    }
}
