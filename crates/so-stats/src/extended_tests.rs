//! Extended two-sample, $k$-sample, goodness-of-fit, multiple-comparison, ordinal/nonlinear
//! association, contingency-table effect-size, proportion, and equivalence hypothesis tests.
//!
//! Includes Ansari–Bradley and Mood scale tests, Epps–Singleton ECF two-sample test,
//! Baumgartner–Weiß–Schindler (BWS) permutation test, Scholz–Stephens $k$-sample
//! Anderson–Darling test, multi-distribution Anderson–Darling (`Normal`, `Exponential`,
//! `Logistic`, `GumbelRight`, `GumbelLeft`), Lilliefors test (`Normal`, `Exponential`),
//! exact-quadrature Dunnett's many-to-one test, $O(n \log n)$ Somers' $D$, Chatterjee's $\xi$,
//! $2 \times 2$ Odds Ratio and Relative Risk with confidence intervals, 5 binomial
//! proportion confidence interval methods, 1- and 2-sample proportion $z$-tests, and
//! two-sample TOST equivalence testing.

use std::f64::consts::{LN_2, PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{Alternative, ConfInt, HypothesisTest, SoError, SoResult, SoRng};
use so_dist::{ChiSquared, ContinuousDist, Normal, StudentT};
use so_linalg::{ColPivQrSolver, Mat, SvdSolver, col_ref_from_slice, col_to_vec};
use so_optim::brent_root;
use so_special::{
    NeumaierSum, betainccinv, betaincinv, gauss_hermite_nodes_weights,
    gauss_legendre_nodes_weights, lgamma, norm_cdf, norm_isf, norm_ppf, norm_sf, softplus,
};

use crate::descriptive::{
    QuantileMethod, TieMethod, iqr, mean_and_sse, rank_average_and_tie_sum, rank_data,
    sorted_finite, standardize_sorted_sample, symmetric_p_value, validate_alpha,
    validate_finite_scalar, validate_min_len_finite, validate_non_empty_finite,
    validate_same_len_finite,
};
use crate::parametric::{anderson_darling_normal, validate_groups};

// ============================================================================
// 1. Ansari–Bradley & Mood Nonparametric Two-Sample Scale Tests
// ============================================================================

/// Exact probability distribution of the untied Ansari–Bradley statistic for sample sizes
/// `(n, m)` via subset-sum DP over symmetric scores $\{1, 1, 2, 2, \dots\}$.
fn ansari_exact_p(n: usize, m: usize, ab_obs: usize, alt: Alternative) -> f64 {
    let total = n + m;
    let scores: Vec<usize> = (1..=total).map(|r| r.min(total + 1 - r)).collect();
    let max_sum: usize = {
        let mut top = scores.clone();
        top.sort_unstable_by(|a, b| b.cmp(a));
        top.iter().take(n).sum()
    };

    // dp[c][s] = probability (normalized incrementally via combinatoric weights or exact f64 counts).
    // Because n, m <= 25 => binom(50, 25) ~ 1.26e14 < 2^53, exact integer counts fit losslessly in f64!
    let mut dp = vec![vec![0.0_f64; max_sum + 1]; n + 1];
    dp[0][0] = 1.0;

    for (idx, &sc) in scores.iter().enumerate() {
        let c_hi = (idx + 1).min(n);
        for c in (1..=c_hi).rev() {
            let prev = dp[c - 1].clone();
            for s in sc..=max_sum {
                dp[c][s] += prev[s - sc];
            }
        }
    }

    let total_ways: f64 = dp[n].iter().sum();
    if total_ways <= 0.0 {
        return 1.0;
    }
    let ab_clamped = ab_obs.min(max_sum);
    let p_le: f64 = dp[n][..=ab_clamped].iter().sum::<f64>() / total_ways;
    let p_ge: f64 = dp[n][ab_clamped..].iter().sum::<f64>() / total_ways;
    match alt {
        // Smaller AB corresponds to larger scale ratio sigma_x / sigma_y!
        Alternative::Greater => p_le.clamp(0.0, 1.0),
        Alternative::Less => p_ge.clamp(0.0, 1.0),
        Alternative::TwoSided => (2.0 * p_le.min(p_ge)).clamp(0.0, 1.0),
    }
}

/// Ansari–Bradley (1960) two-sample nonparametric test for equal scale parameters
/// (matching `scipy.stats.ansari`).
///
/// Uses exact permutation DP when untied and `x.len() <= 25 && y.len() <= 25`, and
/// tie-adjusted asymptotic normal inference otherwise. `Alternative::Greater` tests
/// whether `x` has larger scale than `y` (corresponding to smaller $AB$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample is empty, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn ansari_bradley_test(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_non_empty_finite("y", y)?;

    let n = x.len();
    let m = y.len();
    let total = n + m;
    let nf = n as f64;
    let mf = m as f64;
    let tf = total as f64;

    let mut pooled = Vec::with_capacity(total);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let (ranks, tie_sum) = rank_average_and_tie_sum(&pooled);

    let symrank: Vec<f64> = ranks.iter().map(|&r| r.min(tf - r + 1.0)).collect();
    let ab = NeumaierSum::from_slice(&symrank[..n]).sum();

    let p_value = if tie_sum == 0.0 && n <= 25 && m <= 25 {
        ansari_exact_p(n, m, ab.round() as usize, alt)
    } else if total < 3 {
        1.0
    } else {
        let is_odd = !total.is_multiple_of(2);
        let mean_ab = if is_odd {
            nf * (tf + 1.0).powi(2) / (4.0 * tf)
        } else {
            nf * (tf + 2.0) / 4.0
        };
        let var_ab = if tie_sum > 0.0 {
            let fac: f64 = symrank.iter().map(|&s| s * s).sum();
            if is_odd {
                mf * nf * (16.0 * tf * fac - (tf + 1.0).powi(4)) / (16.0 * tf * tf * (tf - 1.0))
            } else {
                mf * nf * (16.0 * fac - tf * (tf + 2.0).powi(2)) / (16.0 * tf * (tf - 1.0))
            }
        } else if is_odd {
            nf * mf * (tf + 1.0) * (3.0 + tf * tf) / (48.0 * tf * tf)
        } else {
            mf * nf * (tf + 2.0) * (tf - 2.0) / (48.0 * (tf - 1.0))
        };

        if var_ab <= 0.0 || !var_ab.is_finite() {
            1.0
        } else {
            // Positive z indicates larger dispersion in x (smaller AB).
            let z = (mean_ab - ab) / var_ab.sqrt();
            let norm = Normal::standard();
            symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt)
        }
    };

    Ok(HypothesisTest {
        test_name: "Ansari-Bradley scale test".to_owned(),
        statistic: ab,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(ab),
        null_value: None,
        conf_int: None,
    })
}

/// Mood's (1954) two-sample nonparametric squared-rank test for equal scale parameters
/// with Mielke (1967) tie correction (matching `scipy.stats.mood`).
///
/// `statistic` is the standardized normal $z$-score (positive when `x` has larger
/// dispersion than `y`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample is empty or combined
/// size is $< 3$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::InvalidInput`] if all combined values are identical (zero null variance).
pub fn mood_scale_test(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_non_empty_finite("y", y)?;

    let m = x.len();
    let n = y.len();
    let total = m + n;
    if total < 3 {
        return Err(SoError::InsufficientObservations {
            context: "mood_scale_test combined sample".to_owned(),
            required: 3,
            actual: total,
        });
    }
    let mf = m as f64;
    let nf = n as f64;
    let tf = total as f64;

    // Sort tagged observations (val, is_x) to handle both untied and tied cases in O(N log N).
    let mut tagged: Vec<(f64, bool)> = Vec::with_capacity(total);
    for &v in x {
        tagged.push((v, true));
    }
    for &v in y {
        tagged.push((v, false));
    }
    tagged.sort_by(|a, b| a.0.total_cmp(&b.0));

    let e0 = mf * (tf * tf - 1.0) / 12.0;
    let center = 0.5 * (tf + 1.0);
    let mut t_stat = NeumaierSum::new();
    let mut tie_var_corr = NeumaierSum::new();
    let mut has_ties = false;

    let mut start = 0usize;
    while start < total {
        let val = tagged[start].0;
        let mut end = start + 1;
        while end < total && tagged[end].0 == val {
            end += 1;
        }
        let t_cnt = end - start;
        let a_cnt = tagged[start..end].iter().filter(|&&(_, is_x)| is_x).count();
        if t_cnt > 1 {
            has_ties = true;
            let tf_g = t_cnt as f64;
            let s_prev = start as f64;
            let s_curr = end as f64;
            let mid_term = tf - s_curr - s_prev;
            tie_var_corr
                .add(tf_g * (tf_g * tf_g - 1.0) * (tf_g * tf_g - 4.0 + 15.0 * mid_term * mid_term));
        }

        // Exact average of (I - (N+1)/2)^2 over I in (start+1)..=end.
        let mut phi_sum = 0.0_f64;
        for rank_1based in (start + 1)..=end {
            let d = (rank_1based as f64) - center;
            phi_sum += d * d;
        }
        let phi = phi_sum / (t_cnt as f64);
        t_stat.add((a_cnt as f64) * phi);
        start = end;
    }

    let base_var = mf * nf * (tf + 1.0) * (tf * tf - 4.0) / 180.0;
    let var_m = if has_ties {
        base_var - (mf * nf / (180.0 * tf * (tf - 1.0))) * tie_var_corr.sum()
    } else {
        base_var
    };
    if var_m <= 0.0 || !var_m.is_finite() {
        return Err(SoError::InvalidInput(
            "mood_scale_test: degenerate null variance (all values identical or insufficient spread)"
                .to_owned(),
        ));
    }

    let z = (t_stat.sum() - e0) / var_m.sqrt();
    let norm = Normal::standard();
    let p_value = symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt);

    Ok(HypothesisTest {
        test_name: "Mood two-sample scale test".to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(z),
        null_value: Some(0.0),
        conf_int: None,
    })
}

// ============================================================================
// 2. Epps–Singleton ECF Test & Baumgartner–Weiß–Schindler (BWS) Test
// ============================================================================

/// Epps–Singleton (1986) empirical characteristic function two-sample test of equality of
/// distributions (matching `scipy.stats.epps_singleton_2samp`).
///
/// Defaults to evaluation points `t = [0.4, 0.8]` rescaled by the pooled semi-IQR, with
/// the Epps–Singleton small-sample correction when `max(n_x, n_y) < 25`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 5 values,
/// [`SoError::NonFiniteInput`] on non-finite entries, [`SoError::InvalidInput`] if `t` is
/// empty, contains non-positive values, or the pooled semi-IQR is zero, or
/// [`SoError::SingularMatrix`] if the ECF covariance matrix has rank zero.
pub fn epps_singleton_2samp(x: &[f64], y: &[f64], t: Option<&[f64]>) -> SoResult<HypothesisTest> {
    validate_min_len_finite("epps_singleton_2samp", "x", x, 5)?;
    validate_min_len_finite("epps_singleton_2samp", "y", y, 5)?;

    let default_t = [0.4_f64, 0.8_f64];
    let t_pts = t.unwrap_or(&default_t);
    validate_non_empty_finite("t", t_pts)?;
    for (idx, &ti) in t_pts.iter().enumerate() {
        if ti <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "epps_singleton_2samp: t[{idx}] must be strictly positive, got {ti}"
            )));
        }
    }

    let nx = x.len();
    let ny = y.len();
    let n = nx + ny;
    let nxf = nx as f64;
    let nyf = ny as f64;
    let nf = n as f64;

    let mut pooled = Vec::with_capacity(n);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let sigma = iqr(&pooled, QuantileMethod::R7)? * 0.5;
    if sigma <= 0.0 || !sigma.is_finite() {
        return Err(SoError::InvalidInput(
            "epps_singleton_2samp: pooled sample semi-IQR is zero".to_owned(),
        ));
    }

    let k = t_pts.len();
    let d = 2 * k;
    let ts: Vec<f64> = t_pts.iter().map(|&ti| ti / sigma).collect();

    let eval_features = |sample: &[f64]| -> (Vec<f64>, Mat<f64>) {
        let m = sample.len();
        let mf = m as f64;
        let mut feats = vec![vec![0.0_f64; m]; d];
        let mut means = vec![0.0_f64; d];
        for (j, &ts_j) in ts.iter().enumerate() {
            let mut sum_c = NeumaierSum::new();
            let mut sum_s = NeumaierSum::new();
            for (i, &val) in sample.iter().enumerate() {
                let (s_val, c_val) = (ts_j * val).sin_cos();
                feats[j][i] = c_val;
                feats[k + j][i] = s_val;
                sum_c.add(c_val);
                sum_s.add(s_val);
            }
            means[j] = sum_c.sum() / mf;
            means[k + j] = sum_s.sum() / mf;
        }
        // Biased MLE sample covariance (1/m factor), matching Epps & Singleton (1986) / SciPy.
        let mut cov = Mat::<f64>::zeros(d, d);
        for a in 0..d {
            for b in a..d {
                let mut acc = NeumaierSum::new();
                for i in 0..m {
                    acc.add((feats[a][i] - means[a]) * (feats[b][i] - means[b]));
                }
                let v = acc.sum() / mf;
                cov[(a, b)] = v;
                cov[(b, a)] = v;
            }
        }
        (means, cov)
    };

    let (mean_x, cov_x) = eval_features(x);
    let (mean_y, cov_y) = eval_features(y);

    let omega = Mat::from_fn(d, d, |a, b| {
        (nf / nxf) * cov_x[(a, b)] + (nf / nyf) * cov_y[(a, b)]
    });
    let svd = SvdSolver::factor_thin(omega.as_ref())?;
    let rank = svd.rank(None)?;
    if rank == 0 {
        return Err(SoError::SingularMatrix(
            "epps_singleton_2samp: empirical characteristic covariance has rank 0".to_owned(),
        ));
    }
    let omega_inv = svd.pinv(None)?;

    let g_diff: Vec<f64> = mean_x
        .iter()
        .zip(mean_y.iter())
        .map(|(&a, &b)| a - b)
        .collect();
    let mut w = 0.0_f64;
    for a in 0..d {
        let mut row_dot = 0.0_f64;
        for b in 0..d {
            row_dot += omega_inv[(a, b)] * g_diff[b];
        }
        w += g_diff[a] * row_dot;
    }
    w = (nf * w).max(0.0);

    if nx.max(ny) < 25 {
        let corr = 1.0 / (1.0 + nf.powf(-0.45) + 10.1 * (nxf.powf(-1.7) + nyf.powf(-1.7)));
        w *= corr;
    }

    let df = rank as f64;
    let p_value = ChiSquared::new(df)?.sf(w).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Epps-Singleton two-sample test".to_owned(),
        statistic: w,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: Some(w),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Evaluate the Baumgartner–Weiß–Schindler (1998) / Neuhäuser (2005) rank statistic on
/// sorted rank slices `rx` (len $n$) and `ry` (len $m$).
fn bws_statistic_sorted(rx: &[f64], ry: &[f64], two_sided: bool) -> f64 {
    let n = rx.len();
    let m = ry.len();
    let nf = n as f64;
    let mf = m as f64;
    let total = nf + mf;

    let mut bx = NeumaierSum::new();
    let scale_x = mf * total / nf;
    for (idx, &r) in rx.iter().enumerate() {
        let i = (idx + 1) as f64;
        let diff = r - (total / nf) * i;
        let num = if two_sided {
            diff * diff
        } else {
            diff * diff.abs()
        };
        let p = i / (nf + 1.0);
        let den = p * (1.0 - p) * scale_x;
        bx.add(num / den);
    }

    let mut by = NeumaierSum::new();
    let scale_y = nf * total / mf;
    for (idx, &h) in ry.iter().enumerate() {
        let j = (idx + 1) as f64;
        let diff = h - (total / mf) * j;
        let num = if two_sided {
            diff * diff
        } else {
            diff * diff.abs()
        };
        let p = j / (mf + 1.0);
        let den = p * (1.0 - p) * scale_y;
        by.add(num / den);
    }

    let bx_val = bx.sum() / nf;
    let by_val = by.sum() / mf;
    if two_sided {
        0.5 * (bx_val + by_val)
    } else {
        0.5 * (bx_val - by_val)
    }
}

/// Baumgartner–Weiß–Schindler (1998) two-sample nonparametric permutation test
/// (matching `scipy.stats.bws_test`).
///
/// Uses a deterministic `SoRng::seed(seed)` permutation distribution over pooled average
/// ranks (`n_resamples` defaults to `9999`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 observations,
/// [`SoError::InvalidInput`] if `n_resamples == Some(0)`, or [`SoError::NonFiniteInput`] on
/// non-finite entries.
pub fn bws_test(
    x: &[f64],
    y: &[f64],
    alt: Alternative,
    n_resamples: Option<usize>,
    seed: u64,
) -> SoResult<HypothesisTest> {
    validate_min_len_finite("bws_test", "x", x, 2)?;
    validate_min_len_finite("bws_test", "y", y, 2)?;
    let n_perm = n_resamples.unwrap_or(9_999);
    if n_perm == 0 {
        return Err(SoError::InvalidInput(
            "bws_test requires n_resamples >= 1".to_owned(),
        ));
    }

    let n = x.len();
    let m = y.len();
    let mut pooled = Vec::with_capacity(n + m);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let ranks = rank_data(&pooled, TieMethod::Average)?;

    let two_sided = alt == Alternative::TwoSided;
    let mut rx = ranks[..n].to_vec();
    let mut ry = ranks[n..].to_vec();
    rx.sort_unstable_by(f64::total_cmp);
    ry.sort_unstable_by(f64::total_cmp);
    let obs_stat = bws_statistic_sorted(&rx, &ry, two_sided);

    let mut rng = SoRng::seed(seed);
    let mut perm_ranks = ranks;
    let mut extreme = 0usize;
    let tol = 1e-12 * obs_stat.abs().max(1.0);

    for _ in 0..n_perm {
        rng.shuffle(&mut perm_ranks);
        rx.copy_from_slice(&perm_ranks[..n]);
        ry.copy_from_slice(&perm_ranks[n..]);
        rx.sort_unstable_by(f64::total_cmp);
        ry.sort_unstable_by(f64::total_cmp);
        let perm_stat = bws_statistic_sorted(&rx, &ry, two_sided);
        let is_extreme = match alt {
            Alternative::TwoSided | Alternative::Greater => perm_stat >= obs_stat - tol,
            Alternative::Less => perm_stat <= obs_stat + tol,
        };
        if is_extreme {
            extreme += 1;
        }
    }

    let p_value = ((extreme + 1) as f64) / ((n_perm + 1) as f64);

    Ok(HypothesisTest {
        test_name: "Baumgartner-Weiss-Schindler two-sample test".to_owned(),
        statistic: obs_stat,
        p_value: p_value.clamp(0.0, 1.0),
        df: None,
        alternative: alt,
        estimate: Some(obs_stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

// ============================================================================
// 3. k-Sample Anderson–Darling & Multi-Distribution Anderson–Darling + Lilliefors
// ============================================================================

/// Result of the Scholz & Stephens (1987) $k$-sample Anderson–Darling test
/// returned by [`anderson_ksamp`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AndersonKSampResult {
    /// Standardized test statistic $T_{kN} = (A^2_{kN} - (k - 1)) / \sigma_N$.
    pub statistic: f64,
    /// Raw unstandardized $A^2_{kN}$ (or $A^2_{akN}$ when `midrank = true`).
    pub raw_statistic: f64,
    /// Asymptotic critical values at significance levels `[0.25, 0.10, 0.05, 0.025, 0.01, 0.005, 0.001]`.
    pub critical_values: [f64; 7],
    /// Corresponding significance levels `[0.25, 0.10, 0.05, 0.025, 0.01, 0.005, 0.001]`.
    pub significance_levels: [f64; 7],
    /// Interpolated approximate $p$-value (capped at `0.25`, floored at `0.001`, matching SciPy).
    pub p_value: f64,
}

/// Scholz & Stephens (1987) $k$-sample Anderson–Darling test for equality of $k \ge 2$
/// distributions (matching `scipy.stats.anderson_ksamp`).
///
/// Set `midrank = true` (default in SciPy) for the tie-adjusted midrank statistic $A^2_{akN}$
/// or `midrank = false` for the right-continuous statistic $A^2_{kN}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if fewer than 2 groups, any group is empty,
/// or combined sample size $N < 4$, [`SoError::NonFiniteInput`] on non-finite values, or
/// [`SoError::InvalidInput`] if all pooled observations are identical.
pub fn anderson_ksamp(groups: &[&[f64]], midrank: bool) -> SoResult<AndersonKSampResult> {
    let total_n = validate_groups("anderson_ksamp", groups, 2, 1)?;
    if total_n < 4 {
        return Err(SoError::InsufficientObservations {
            context: "anderson_ksamp total observations".to_owned(),
            required: 4,
            actual: total_n,
        });
    }

    let k = groups.len();
    let mut z = Vec::with_capacity(total_n);
    let mut sorted_groups: Vec<Vec<f64>> = Vec::with_capacity(k);
    for g in groups {
        let sg = sorted_finite("group", g)?;
        z.extend_from_slice(&sg);
        sorted_groups.push(sg);
    }
    z.sort_unstable_by(f64::total_cmp);

    // Build distinct sorted pooled values Z* along with multiplicities l_j and left offsets.
    let mut z_star = Vec::new();
    let mut left_idx = Vec::new();
    let mut mult = Vec::new();
    let mut pos = 0usize;
    while pos < total_n {
        let val = z[pos];
        let mut end = pos + 1;
        while end < total_n && z[end] == val {
            end += 1;
        }
        z_star.push(val);
        left_idx.push(pos);
        mult.push(end - pos);
        pos = end;
    }

    if z_star.len() < 2 {
        return Err(SoError::InvalidInput(
            "anderson_ksamp requires more than one distinct pooled observation".to_owned(),
        ));
    }

    let nf = total_n as f64;
    let l_star = z_star.len();
    let mut raw_a2 = 0.0_f64;

    if midrank {
        let mut bj = Vec::with_capacity(l_star);
        for j in 0..l_star {
            bj.push((left_idx[j] as f64) + 0.5 * (mult[j] as f64));
        }
        for sg in &sorted_groups {
            let ni = sg.len() as f64;
            let mut inner = NeumaierSum::new();
            for j in 0..l_star {
                let target = z_star[j];
                let left = sg.partition_point(|&v| v < target);
                let right = sg.partition_point(|&v| v <= target);
                let mij = (right as f64) - 0.5 * ((right - left) as f64);
                let lj = mult[j] as f64;
                let num = nf * mij - bj[j] * ni;
                let den = bj[j] * (nf - bj[j]) - 0.25 * nf * lj;
                if den > 0.0 {
                    inner.add((lj / nf) * (num * num) / den);
                }
            }
            raw_a2 += inner.sum() / ni;
        }
        raw_a2 *= (nf - 1.0) / nf;
    } else {
        let mut cum = 0usize;
        let mut bj = Vec::with_capacity(l_star - 1);
        for &m_j in &mult[..l_star - 1] {
            cum += m_j;
            bj.push(cum as f64);
        }
        for sg in &sorted_groups {
            let ni = sg.len() as f64;
            let mut inner = NeumaierSum::new();
            for j in 0..(l_star - 1) {
                let target = z_star[j];
                let mij = sg.partition_point(|&v| v <= target) as f64;
                let lj = mult[j] as f64;
                let num = nf * mij - bj[j] * ni;
                let den = bj[j] * (nf - bj[j]);
                if den > 0.0 {
                    inner.add((lj / nf) * (num * num) / den);
                }
            }
            raw_a2 += inner.sum() / ni;
        }
    }

    // Scholz & Stephens (1987) exact finite-sample variance sigma_N^2.
    let h_inv_n: f64 = groups.iter().map(|g| 1.0 / (g.len() as f64)).sum();
    let mut hs_cs = Vec::with_capacity(total_n - 2);
    let mut running = 0.0_f64;
    for idx in (2..total_n).rev() {
        running += 1.0 / (idx as f64);
        hs_cs.push(running);
    }
    let h_harm = hs_cs.last().copied().unwrap_or(0.0) + 1.0;
    let mut g_acc = NeumaierSum::new();
    for (offset, &val) in hs_cs.iter().enumerate() {
        g_acc.add(val / ((offset + 2) as f64));
    }
    let g_val = g_acc.sum();

    let kf = k as f64;
    let a = (4.0 * g_val - 6.0) * (kf - 1.0) + (10.0 - 6.0 * g_val) * h_inv_n;
    let b = (2.0 * g_val - 4.0) * kf * kf
        + 8.0 * h_harm * kf
        + (2.0 * g_val - 14.0 * h_harm - 4.0) * h_inv_n
        - 8.0 * h_harm
        + 4.0 * g_val
        - 6.0;
    let c = (6.0 * h_harm + 2.0 * g_val - 2.0) * kf * kf
        + (4.0 * h_harm - 4.0 * g_val + 6.0) * kf
        + (2.0 * h_harm - 6.0) * h_inv_n
        + 4.0 * h_harm;
    let d = (2.0 * h_harm + 6.0) * kf * kf - 4.0 * h_harm * kf;
    let sigma2 =
        (a * nf.powi(3) + b * nf * nf + c * nf + d) / ((nf - 1.0) * (nf - 2.0) * (nf - 3.0));
    if sigma2 <= 0.0 || !sigma2.is_finite() {
        return Err(SoError::NumericalInstability(
            "anderson_ksamp: non-positive variance sigma_N^2".to_owned(),
        ));
    }

    let m = (k - 1) as f64;
    let stat = (raw_a2 - m) / sigma2.sqrt();

    // Table 2 of Scholz & Stephens (1987).
    const B0: [f64; 7] = [0.675, 1.281, 1.645, 1.96, 2.326, 2.573, 3.085];
    const B1: [f64; 7] = [-0.245, 0.25, 0.678, 1.149, 1.822, 2.364, 3.615];
    const B2: [f64; 7] = [-0.105, -0.305, -0.362, -0.391, -0.396, -0.345, -0.154];
    const SIG: [f64; 7] = [0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001];

    let sqrt_m = m.sqrt();
    let critical_values: [f64; 7] = std::array::from_fn(|j| B0[j] + B1[j] / sqrt_m + B2[j] / m);

    let p_value = if stat <= critical_values[0] {
        SIG[0]
    } else if stat >= critical_values[6] {
        SIG[6]
    } else {
        // Quadratic least-squares fit of ln(SIG) on critical_values (exact match to SciPy polyfit(critical, log(sig), 2)).
        let vand = Mat::from_fn(7, 3, |i, j| match j {
            0 => critical_values[i] * critical_values[i],
            1 => critical_values[i],
            _ => 1.0,
        });
        let log_sig: Vec<f64> = SIG.iter().map(|&s| s.ln()).collect();
        let qr = ColPivQrSolver::factor(vand.as_ref(), None)?;
        let coef = col_to_vec(qr.solve_ls(col_ref_from_slice(&log_sig))?.as_ref());
        (coef[0] * stat * stat + coef[1] * stat + coef[2])
            .exp()
            .clamp(SIG[6], SIG[0])
    };

    Ok(AndersonKSampResult {
        statistic: stat,
        raw_statistic: raw_a2,
        critical_values,
        significance_levels: SIG,
        p_value,
    })
}

/// Parametric family for [`anderson_darling_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdDistribution {
    /// Gaussian distribution with unknown mean and variance.
    #[default]
    Normal,
    /// One-parameter exponential distribution with unknown scale ($\mu = 0$, $x > 0$).
    Exponential,
    /// Logistic distribution with unknown location and scale.
    Logistic,
    /// Right-skewed Gumbel distribution (extreme value type I for maxima).
    GumbelRight,
    /// Left-skewed Gumbel distribution (extreme value type I for minima).
    GumbelLeft,
}

/// Compute raw Anderson–Darling statistic $A^2 = -n - \frac{1}{n} \sum_{i=0}^{n-1} (2i + 1)(\ln F_i + \ln S_{n-1-i})$.
fn a2_from_log_cdf_sf(log_cdf: &[f64], log_sf: &[f64]) -> f64 {
    let n = log_cdf.len();
    let nf = n as f64;
    let mut acc = NeumaierSum::new();
    for i in 0..n {
        let w = (2 * i + 1) as f64;
        acc.add(w * (log_cdf[i] + log_sf[n - 1 - i]));
    }
    (-nf - acc.sum() / nf).max(0.0)
}

/// MLE of `(loc, scale)` for a Logistic distribution via damped Newton–Raphson.
fn fit_logistic_mle(x: &[f64]) -> SoResult<(f64, f64)> {
    let n = x.len() as f64;
    let (mut loc, sse) = mean_and_sse(x);
    let sd = (sse / (n - 1.0)).sqrt();
    if sd <= 0.0 {
        return Err(SoError::InvalidInput(
            "anderson_darling_test(Logistic): sample has zero variance".to_owned(),
        ));
    }
    let mut log_s = (sd * 3.0_f64.sqrt() / PI).ln();

    for _ in 0..50 {
        let s = log_s.exp();
        let inv_s = 1.0 / s;
        let mut g_loc = 0.0_f64;
        let mut g_ls = 0.0_f64;
        let mut h_ll = 0.0_f64;
        let mut h_ls = 0.0_f64;
        let mut h_ss = 0.0_f64;

        for &xi in x {
            let z = (xi - loc) * inv_s;
            let p = if z >= 0.0 {
                let ez = (-z).exp();
                1.0 / (1.0 + ez)
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            let w = p * (1.0 - p);
            let t = 2.0 * p - 1.0; // tanh(z / 2)
            // Log-likelihood: -log_s - z - 2*ln(1 + exp(-z)) = -log_s - ln(2) - ...
            // d ll / d loc = (1/s) * (2p - 1)
            // d ll / d log_s = -1 + z * (2p - 1)
            g_loc += t * inv_s;
            g_ls += z * t - 1.0;

            // Negative Hessian entries (positive definite):
            // -d2 ll / d loc^2 = (2/s^2) w
            // -d2 ll / d loc d log_s = (1/s) * (t + 2 z w)
            // -d2 ll / d log_s^2 = z * t + 2 * z^2 * w
            h_ll += 2.0 * w * inv_s * inv_s;
            h_ls += (t + 2.0 * z * w) * inv_s;
            h_ss += z * t + 2.0 * z * z * w;
        }

        let det = h_ll * h_ss - h_ls * h_ls;
        if det <= 1e-24 || !det.is_finite() {
            break;
        }
        let d_loc = (h_ss * g_loc - h_ls * g_ls) / det;
        let d_ls = (-h_ls * g_loc + h_ll * g_ls) / det;
        let step_norm = d_loc.abs() + d_ls.abs();
        let scale_step = if d_ls.abs() > 1.0 {
            1.0 / d_ls.abs()
        } else {
            1.0
        };
        loc += scale_step * d_loc;
        log_s += scale_step * d_ls;
        if step_norm < 1e-12 {
            break;
        }
    }

    let scale = log_s.exp();
    if !loc.is_finite() || !scale.is_finite() || scale <= 0.0 {
        return Err(SoError::NumericalInstability(
            "anderson_darling_test(Logistic): MLE failed to converge".to_owned(),
        ));
    }
    Ok((loc, scale))
}

/// Exact MLE of `(loc, scale)` for a right-skewed Gumbel distribution via 1D Brent root-finding.
fn fit_gumbel_right_mle(x: &[f64]) -> SoResult<(f64, f64)> {
    let n = x.len() as f64;
    let (mean, sse) = mean_and_sse(x);
    let sd = (sse / (n - 1.0)).sqrt();
    if sd <= 0.0 {
        return Err(SoError::InvalidInput(
            "anderson_darling_test(Gumbel): sample has zero variance".to_owned(),
        ));
    }

    // Score equation for scale s > 0: f(s) = mean - s - (sum x_i exp(-x_i / s)) / (sum exp(-x_i / s)) = 0.
    // Shift by x_min to avoid exp overflow/underflow.
    let x_min = x.iter().copied().fold(f64::INFINITY, f64::min);
    let score_s = |s: f64| -> f64 {
        let mut num = NeumaierSum::new();
        let mut den = NeumaierSum::new();
        for &xi in x {
            let w = (-(xi - x_min) / s).exp();
            num.add(xi * w);
            den.add(w);
        }
        mean - s - num.sum() / den.sum()
    };

    let s0 = sd * 6.0_f64.sqrt() / PI;
    let mut lo = s0 * 0.1;
    let mut hi = s0 * 10.0;
    for _ in 0..30 {
        if score_s(lo) > 0.0 {
            break;
        }
        lo *= 0.25;
    }
    for _ in 0..30 {
        if score_s(hi) < 0.0 {
            break;
        }
        hi *= 4.0;
    }

    let scale = brent_root(score_s, lo, hi, 1e-13, 120)?;
    let mut sum_w = NeumaierSum::new();
    for &xi in x {
        sum_w.add((-(xi - x_min) / scale).exp());
    }
    let loc = x_min - scale * (sum_w.sum() / n).ln();
    Ok((loc, scale))
}

/// Multi-distribution composite Anderson–Darling goodness-of-fit test with Stephens (1986)
/// modified $A^{*2}$ finite-sample adjustment and approximate $p$-values
/// (matching `scipy.stats.anderson` across `Normal`, `Exponential`, `Logistic`,
/// `GumbelRight`, and `GumbelLeft`).
///
/// `statistic` reports raw $A^2$; `estimate` reports the Stephens-adjusted $A^{*2}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::NonFiniteInput`]
/// on non-finite values, or [`SoError::InvalidInput`] if sample variance is zero (or
/// `Exponential` receives non-positive data).
pub fn anderson_darling_test(x: &[f64], dist: AdDistribution) -> SoResult<HypothesisTest> {
    if dist == AdDistribution::Normal {
        return anderson_darling_normal(x);
    }
    validate_min_len_finite("anderson_darling_test", "x", x, 3)?;
    let y = sorted_finite("x", x)?;
    let n = y.len();
    let nf = n as f64;

    match dist {
        AdDistribution::Normal => anderson_darling_normal(x),
        AdDistribution::Exponential => {
            if y[0] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "anderson_darling_test(Exponential) requires non-negative data; min = {}",
                    y[0]
                )));
            }
            let (mean, _) = mean_and_sse(&y);
            if mean <= 0.0 {
                return Err(SoError::InvalidInput(
                    "anderson_darling_test(Exponential): sample mean must be strictly positive"
                        .to_owned(),
                ));
            }
            let mut log_cdf = Vec::with_capacity(n);
            let mut log_sf = Vec::with_capacity(n);
            for &yi in &y {
                let w = (yi / mean).max(1e-300);
                let lc = (-(-w).exp_m1()).max(1e-300).ln();
                log_cdf.push(lc);
                log_sf.push(-w);
            }
            let a2 = a2_from_log_cdf_sf(&log_cdf, &log_sf);
            let a_star = a2 * (1.0 + 0.6 / nf);
            // D'Agostino & Stephens (1986) Table 4.14 p-value approximation for Exponential.
            let p_value = if a_star >= 10.0 {
                (0.731 - 3.009 * a_star).exp()
            } else if a_star >= 0.95 {
                (0.731 - 3.009 * a_star + 0.15 * a_star * a_star).exp()
            } else if a_star >= 0.51 {
                (0.9209 - 3.353 * a_star + 0.300 * a_star * a_star).exp()
            } else if a_star >= 0.26 {
                1.0 - (-6.1327 + 20.218 * a_star - 18.663 * a_star * a_star).exp()
            } else {
                1.0 - (-12.2204 + 67.459 * a_star - 110.3 * a_star * a_star).exp()
            }
            .clamp(0.0, 1.0);

            Ok(HypothesisTest {
                test_name: "Anderson-Darling exponential test".to_owned(),
                statistic: a2,
                p_value,
                df: None,
                alternative: Alternative::Greater,
                estimate: Some(a_star),
                null_value: Some(0.0),
                conf_int: None,
            })
        }
        AdDistribution::Logistic => {
            // Standardize sorted sample into dimensionless O(1) coordinates so Newton MLE
            // is strictly location- and scale-invariant across the full IEEE-754 range.
            let z_sorted = standardize_sorted_sample(&y, "anderson_darling_test(Logistic)")?;
            let (loc_z, scale_z) = fit_logistic_mle(&z_sorted)?;
            let mut log_cdf = Vec::with_capacity(n);
            let mut log_sf = Vec::with_capacity(n);
            for &zi in &z_sorted {
                let w = (zi - loc_z) / scale_z;
                log_cdf.push(-softplus(-w));
                log_sf.push(-softplus(w));
            }
            let a2 = a2_from_log_cdf_sf(&log_cdf, &log_sf);
            let a_star = a2 * (1.0 + 0.25 / nf);
            // Stephens (1986) Table 4.22 quadratic log-p fit with monotone exponential tail continuation.
            const C2: f64 = 0.235_222_85;
            const C1: f64 = -7.031_870_74;
            const C0: f64 = 1.567_884_75;
            let p_value = if a_star > 1.01 {
                let log_p_at_cut = C2 * 1.01 * 1.01 + C1 * 1.01 + C0;
                let slope = 2.0 * C2 * 1.01 + C1;
                (log_p_at_cut + slope * (a_star - 1.01)).exp()
            } else if a_star >= 0.426 {
                (C2 * a_star * a_star + C1 * a_star + C0).exp()
            } else {
                let p_cut = (C2 * 0.426 * 0.426 + C1 * 0.426 + C0).exp();
                1.0 - (1.0 - p_cut) * (a_star / 0.426).powi(2)
            }
            .clamp(0.0, 1.0);

            Ok(HypothesisTest {
                test_name: "Anderson-Darling logistic test".to_owned(),
                statistic: a2,
                p_value,
                df: None,
                alternative: Alternative::Greater,
                estimate: Some(a_star),
                null_value: Some(0.0),
                conf_int: None,
            })
        }
        AdDistribution::GumbelRight | AdDistribution::GumbelLeft => {
            let z_sorted = standardize_sorted_sample(&y, "anderson_darling_test(Gumbel)")?;
            let (log_cdf, log_sf, name) = if dist == AdDistribution::GumbelRight {
                let (loc_z, scale_z) = fit_gumbel_right_mle(&z_sorted)?;
                let mut lc = Vec::with_capacity(n);
                let mut ls = Vec::with_capacity(n);
                for &zi in &z_sorted {
                    let w = (zi - loc_z) / scale_z;
                    let ew = (-w).exp();
                    lc.push(-ew);
                    ls.push((-(-ew).exp_m1()).max(1e-300).ln());
                }
                (lc, ls, "Anderson-Darling Gumbel (right) test")
            } else {
                // X ~ GumbelLeft(loc, scale) <=> -X ~ GumbelRight(-loc, scale).
                let neg_z: Vec<f64> = z_sorted.iter().map(|&v| -v).collect();
                let (neg_loc_z, scale_z) = fit_gumbel_right_mle(&neg_z)?;
                let loc_z = -neg_loc_z;
                let mut lc = Vec::with_capacity(n);
                let mut ls = Vec::with_capacity(n);
                for &zi in &z_sorted {
                    let w = (zi - loc_z) / scale_z;
                    let ew = w.exp();
                    lc.push((-(-ew).exp_m1()).max(1e-300).ln());
                    ls.push(-ew);
                }
                (lc, ls, "Anderson-Darling Gumbel (left) test")
            };
            let a2 = a2_from_log_cdf_sf(&log_cdf, &log_sf);
            let a_star = a2 * (1.0 + 0.2 / nf.sqrt());
            // Stephens (1986) Table 4.17 quadratic log-p fit (strictly decreasing on (0, inf)).
            const G2: f64 = -0.080_449_2;
            const G1: f64 = -5.596_140_94;
            const G0: f64 = 1.287_383_05;
            let p_value = if a_star >= 0.474 {
                (G2 * a_star * a_star + G1 * a_star + G0).exp()
            } else {
                let p_cut = (G2 * 0.474 * 0.474 + G1 * 0.474 + G0).exp();
                1.0 - (1.0 - p_cut) * (a_star / 0.474).powi(2)
            }
            .clamp(0.0, 1.0);

            Ok(HypothesisTest {
                test_name: name.to_owned(),
                statistic: a2,
                p_value,
                df: None,
                alternative: Alternative::Greater,
                estimate: Some(a_star),
                null_value: Some(0.0),
                conf_int: None,
            })
        }
    }
}

/// Parametric family for [`lilliefors_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LillieforsDist {
    /// Gaussian distribution with estimated mean and standard deviation ($n \ge 4$).
    #[default]
    Normal,
    /// Exponential distribution with estimated rate ($n \ge 3$, $x \ge 0$).
    Exponential,
}

/// Interpolate the Lilliefors survival probability from statsmodels' 10M-simulation
/// asymptotic critical value response surface $\ln \mathrm{cv}_q(n) = b_q + c_0 \ln n + c_1 (\ln n)^2$.
fn lilliefors_table_p_value(d_stat: f64, n: usize, dist: LillieforsDist) -> f64 {
    const PROBS: [f64; 14] = [
        0.99, 0.95, 0.90, 0.75, 0.50, 0.25, 0.10, 0.075, 0.05, 0.025, 0.01, 0.005, 0.003, 0.001,
    ];
    const NORM_B: [f64; 14] = [
        -1.171_149_69,
        -1.032_982_77,
        -0.955_181_14,
        -0.819_121_69,
        -0.660_734_8,
        -0.498_610_04,
        -0.354_461_39,
        -0.317_371_93,
        -0.269_698_88,
        -0.197_997_7,
        -0.117_096_49,
        -0.063_987_77,
        -0.028_186_3,
        0.041_297_56,
    ];
    const EXP_B: [f64; 14] = [
        -1.049_888_75,
        -0.898_250_66,
        -0.811_970_37,
        -0.660_000_08,
        -0.481_420_9,
        -0.297_372_72,
        -0.133_974_74,
        -0.092_201_04,
        -0.038_687_89,
        0.041_194_3,
        0.130_122,
        0.188_240_4,
        0.227_126_71,
        0.301_896_77,
    ];

    let (b_arr, c0, c1) = match dist {
        LillieforsDist::Normal => (&NORM_B, -0.450_685_79, -0.003_567_41),
        LillieforsDist::Exponential => (&EXP_B, -0.464_440_21, -0.002_525_28),
    };

    let ln_n = (n as f64).ln();
    let shift = c0 * ln_n + c1 * ln_n * ln_n;
    let cvs: [f64; 14] = std::array::from_fn(|i| (b_arr[i] + shift).exp());

    if d_stat <= cvs[0] {
        return PROBS[0];
    }
    if d_stat >= cvs[13] {
        if dist == LillieforsDist::Normal {
            // Smooth Dallal & Wilkinson (1986) tail continuation below 0.001.
            let (d_eff, n_eff) = if n > 100 {
                (d_stat * ((n as f64) / 100.0).powf(0.49), 100.0)
            } else {
                (d_stat, n as f64)
            };
            let dw = (-7.01256 * d_eff * d_eff * (n_eff + 2.78019)
                + 2.99587 * d_eff * (n_eff + 2.78019).sqrt()
                - 0.122119
                + 0.974598 / n_eff.sqrt()
                + 1.67997 / n_eff)
                .exp();
            return dw.clamp(0.0, PROBS[13]);
        }
        return PROBS[13];
    }

    for i in 0..13 {
        if d_stat >= cvs[i] && d_stat <= cvs[i + 1] {
            let frac = (d_stat - cvs[i]) / (cvs[i + 1] - cvs[i]);
            return (PROBS[i] + frac * (PROBS[i + 1] - PROBS[i])).clamp(0.0, 1.0);
        }
    }
    PROBS[13]
}

/// Lilliefors (1967, 1969) composite Kolmogorov–Smirnov goodness-of-fit test with estimated
/// location/scale parameters (matching `statsmodels.stats.diagnostic.lilliefors`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $n < 4$ (`Normal`) or $n < 3$ (`Exponential`),
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if sample
/// variance is zero (`Normal`) or data contains negative values / non-positive mean (`Exponential`).
pub fn lilliefors_test(x: &[f64], dist: LillieforsDist) -> SoResult<HypothesisTest> {
    let min_n = match dist {
        LillieforsDist::Normal => 4,
        LillieforsDist::Exponential => 3,
    };
    validate_min_len_finite("lilliefors_test", "x", x, min_n)?;
    let y = sorted_finite("x", x)?;
    let n = y.len();
    let nf = n as f64;

    let mut d_max = 0.0_f64;
    let test_name = match dist {
        LillieforsDist::Normal => {
            let z = standardize_sorted_sample(&y, "lilliefors_test(Normal)")?;
            for (i, &zi) in z.iter().enumerate() {
                let f = norm_cdf(zi);
                let upper = ((i + 1) as f64) / nf - f;
                let lower = f - (i as f64) / nf;
                d_max = d_max.max(upper).max(lower);
            }
            "Lilliefors normality test"
        }
        LillieforsDist::Exponential => {
            if y[0] < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "lilliefors_test(Exponential) requires non-negative data; min = {}",
                    y[0]
                )));
            }
            let (mean, _) = mean_and_sse(&y);
            if mean <= 0.0 {
                return Err(SoError::InvalidInput(
                    "lilliefors_test(Exponential): sample mean must be strictly positive"
                        .to_owned(),
                ));
            }
            for (i, &yi) in y.iter().enumerate() {
                let f = -(-(yi / mean)).exp_m1();
                let upper = ((i + 1) as f64) / nf - f;
                let lower = f - (i as f64) / nf;
                d_max = d_max.max(upper).max(lower);
            }
            "Lilliefors exponential test"
        }
    };

    let p_value = lilliefors_table_p_value(d_max, n, dist);
    Ok(HypothesisTest {
        test_name: test_name.to_owned(),
        statistic: d_max,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(d_max),
        null_value: Some(0.0),
        conf_int: None,
    })
}

// ============================================================================
// 4. Dunnett's Many-to-One Multiple-Comparison Test (Exact 2D Quadrature)
// ============================================================================

/// Result of Dunnett's (1955) many-to-one multiple-comparison test against a control group,
/// returned by [`dunnett_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DunnettResult {
    /// Dunnett $t$-statistics for each treatment group compared to `control`.
    pub statistics: Vec<f64>,
    /// Family-wise multiplicity-adjusted $p$-values from the exact equicorrelated multivariate-$t$ CDF.
    pub p_values: Vec<f64>,
    /// Pooled within-group residual degrees of freedom $N - (k + 1)$.
    pub df: f64,
    /// Difference in group means $\bar{x}_i - \bar{x}_0$ for each treatment.
    pub mean_diffs: Vec<f64>,
    /// Pooled within-group standard deviation $s_p$.
    pub pooled_std: f64,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
}

/// Precomputed 2D Gauss–Legendre and Gauss–Hermite quadrature nodes for Dunnett's test.
struct DunnettQuad {
    gl_x: Vec<f64>,
    gl_w: Vec<f64>,
    z_nodes: Vec<f64>,
    z_weights: Vec<f64>,
}

/// Cancellation-free exact tail probability $1 - P(\dots)$ for the one-factor product-correlation
/// multivariate-$t$ distribution ($\rho_{ij} = \lambda_i \lambda_j$) via 2D Gauss–Legendre × Gauss–Hermite quadrature.
fn dunnett_mvt_pvalue(
    stat: f64,
    lams: &[f64],
    df: f64,
    alt: Alternative,
    quad: &DunnettQuad,
) -> SoResult<f64> {
    if lams.len() == 1 {
        let t_dist = StudentT::new(df)?;
        return Ok(symmetric_p_value(
            t_dist.cdf(stat),
            t_dist.sf(stat),
            t_dist.sf(stat.abs()),
            alt,
        ));
    }

    let c = match alt {
        Alternative::TwoSided => stat.abs(),
        Alternative::Greater => stat,
        Alternative::Less => -stat,
    };
    let is_two_sided = alt == Alternative::TwoSided;

    // Cancellation-free 1 - prod_j a_j = sum_j b_j * prod_{m < j} a_m for a given (s, z).
    let inner_tail_prob = |s: f64| -> f64 {
        let mut inner = 0.0_f64;
        for (&zn, &zw) in quad.z_nodes.iter().zip(quad.z_weights.iter()) {
            let mut prefix_prod = 1.0_f64;
            let mut tail_sum = 0.0_f64;
            for &lam in lams {
                let denom = (1.0 - lam * lam).sqrt();
                let (a_j, b_j) = if is_two_sided {
                    let hi = (c * s + lam * zn) / denom;
                    let lo = (-c * s + lam * zn) / denom;
                    let b = (norm_sf(hi) + norm_cdf(lo)).clamp(0.0, 1.0);
                    let a = (1.0 - b).clamp(0.0, 1.0);
                    (a, b)
                } else {
                    let hi = (c * s + lam * zn) / denom;
                    let b = norm_sf(hi).clamp(0.0, 1.0);
                    let a = norm_cdf(hi).clamp(0.0, 1.0);
                    (a, b)
                };
                tail_sum += b_j * prefix_prod;
                prefix_prod *= a_j;
            }
            inner += zw * tail_sum;
        }
        inner
    };

    if df > 1e5 {
        return Ok(inner_tail_prob(1.0).clamp(0.0, 1.0));
    }

    let chi2 = ChiSquared::new(df)?;
    let s_lo = (chi2.ppf(1e-12).max(0.0) / df).sqrt();
    let s_med = (chi2.ppf(0.5) / df).sqrt();
    let s_hi = (chi2.isf(1e-12) / df).sqrt();
    let half_df = 0.5 * df;
    let log_const = LN_2 + half_df * half_df.ln() - lgamma(half_df);

    let mut total = 0.0_f64;
    for (lo, hi) in [(s_lo, s_med), (s_med, s_hi)] {
        if hi <= lo {
            continue;
        }
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (&xi, &wi) in quad.gl_x.iter().zip(quad.gl_w.iter()) {
            let s = mid + half * xi;
            if s <= 0.0 {
                continue;
            }
            let log_fs = log_const + (df - 1.0) * s.ln() - half_df * s * s;
            if log_fs < -740.0 {
                continue;
            }
            total += (half * wi) * log_fs.exp() * inner_tail_prob(s);
        }
    }
    Ok(total.clamp(0.0, 1.0))
}

/// Dunnett's (1955) single-step multiple-comparison test of $k \ge 1$ treatment groups against
/// a single control group using exact deterministic 2D multivariate-$t$ quadrature
/// (matching `scipy.stats.dunnett`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `treatments` is empty, any group is empty,
/// or residual degrees of freedom $N - (k + 1) \le 0$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if pooled within-group variance is zero.
pub fn dunnett_test(
    treatments: &[&[f64]],
    control: &[f64],
    alt: Alternative,
) -> SoResult<DunnettResult> {
    if treatments.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "dunnett_test treatment groups".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_non_empty_finite("control", control)?;
    let mut total_n = control.len();
    for (idx, g) in treatments.iter().enumerate() {
        validate_min_len_finite(
            &format!("dunnett_test treatment[{idx}]"),
            &format!("treatment[{idx}]"),
            g,
            1,
        )?;
        total_n += g.len();
    }

    let k = treatments.len();
    if total_n <= k + 1 {
        return Err(SoError::InsufficientObservations {
            context: "dunnett_test residual df".to_owned(),
            required: k + 2,
            actual: total_n,
        });
    }

    let (mean_ctrl, sse_ctrl) = mean_and_sse(control);
    let mut ssw = NeumaierSum::new();
    ssw.add(sse_ctrl);
    let mut mean_diffs = Vec::with_capacity(k);
    for g in treatments {
        let (m_i, sse_i) = mean_and_sse(g);
        ssw.add(sse_i);
        mean_diffs.push(m_i - mean_ctrl);
    }

    let df = (total_n - k - 1) as f64;
    let mse = ssw.sum() / df;
    if mse <= 0.0 {
        return Err(SoError::InvalidInput(
            "dunnett_test: pooled within-group variance is zero".to_owned(),
        ));
    }
    let pooled_std = mse.sqrt();
    let n0 = control.len() as f64;

    let mut statistics = Vec::with_capacity(k);
    let mut lams = Vec::with_capacity(k);
    for (i, g) in treatments.iter().enumerate() {
        let ni = g.len() as f64;
        let se_i = pooled_std * (1.0 / ni + 1.0 / n0).sqrt();
        statistics.push(mean_diffs[i] / se_i);
        lams.push((ni / (ni + n0)).sqrt());
    }

    let (gl_x, gl_w) = gauss_legendre_nodes_weights(32);
    let (gh_x, gh_w) = gauss_hermite_nodes_weights(40);
    let inv_sqrt_pi = 1.0 / PI.sqrt();
    let quad = DunnettQuad {
        gl_x,
        gl_w,
        z_nodes: gh_x.iter().map(|&x| x * SQRT_2).collect(),
        z_weights: gh_w.iter().map(|&w| w * inv_sqrt_pi).collect(),
    };

    let mut p_values = Vec::with_capacity(k);
    for &stat in &statistics {
        p_values.push(dunnett_mvt_pvalue(stat, &lams, df, alt, &quad)?);
    }

    Ok(DunnettResult {
        statistics,
        p_values,
        df,
        mean_diffs,
        pooled_std,
        alternative: alt,
    })
}

// ============================================================================
// 5. Somers' D & Chatterjee's Xi Association Measures
// ============================================================================

/// Compact 1-indexed Fenwick tree (Binary Indexed Tree) for exact $O(n \log n)$
/// concordant/discordant pair counting in [`somers_d`].
struct FenwickTree {
    bit: Vec<i64>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            bit: vec![0; size + 1],
        }
    }

    fn add(&mut self, mut idx: usize, delta: i64) {
        let len = self.bit.len();
        while idx < len {
            self.bit[idx] += delta;
            idx += idx.isolate_lowest_one();
        }
    }

    fn sum(&self, mut idx: usize) -> i64 {
        let mut acc = 0_i64;
        while idx > 0 {
            acc += self.bit[idx];
            idx &= idx - 1;
        }
        acc
    }
}

/// Somers' $D(Y \mid X)$ asymmetric ordinal association statistic with exact asymptotic
/// standard error (matching `scipy.stats.somersd`).
///
/// Computed in $O(n \log n)$ time and $O(n)$ memory via Fenwick-tree concordance sweeps,
/// handling arbitrary continuous or tied ordinal data identically to the full contingency-table
/// formulation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite entries, or [`SoError::InvalidInput`] if `x` or `y` is constant.
pub fn somers_d(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_same_len_finite("somers_d", "x", x, "y", y, 2)?;
    let n = x.len();

    // Coordinate-compress y into 1-based dense ranks 1..=ny_unique.
    let mut y_unique = y.to_vec();
    y_unique.sort_unstable_by(f64::total_cmp);
    y_unique.dedup();
    if y_unique.len() < 2 {
        return Err(SoError::InvalidInput(
            "somers_d is undefined when y is constant".to_owned(),
        ));
    }
    let m_y = y_unique.len();
    let y_rank: Vec<usize> = y
        .iter()
        .map(|&v| y_unique.partition_point(|&u| u < v) + 1)
        .collect();

    // Sort indices by x ascending.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

    // Identify x-tie groups.
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < n {
        let xv = x[order[start]];
        let mut end = start + 1;
        while end < n && x[order[end]] == xv {
            end += 1;
        }
        groups.push((start, end));
        start = end;
    }
    if groups.len() < 2 {
        return Err(SoError::InvalidInput(
            "somers_d is undefined when x is constant".to_owned(),
        ));
    }

    let mut a_cnt = vec![0_i64; n];
    let mut d_cnt = vec![0_i64; n];

    // Forward sweep: count points with x_k < x_i.
    let mut bit_fwd = FenwickTree::new(m_y);
    let mut inserted = 0_i64;
    for &(gs, ge) in &groups {
        for &idx in &order[gs..ge] {
            let yr = y_rank[idx];
            let less_y = bit_fwd.sum(yr - 1);
            let le_y = bit_fwd.sum(yr);
            a_cnt[idx] += less_y;
            d_cnt[idx] += inserted - le_y;
        }
        for &idx in &order[gs..ge] {
            bit_fwd.add(y_rank[idx], 1);
            inserted += 1;
        }
    }

    // Backward sweep: count points with x_k > x_i.
    let mut bit_bwd = FenwickTree::new(m_y);
    let mut inserted_bwd = 0_i64;
    for &(gs, ge) in groups.iter().rev() {
        for &idx in &order[gs..ge] {
            let yr = y_rank[idx];
            let less_y = bit_bwd.sum(yr - 1);
            let le_y = bit_bwd.sum(yr);
            a_cnt[idx] += inserted_bwd - le_y;
            d_cnt[idx] += less_y;
        }
        for &idx in &order[gs..ge] {
            bit_bwd.add(y_rank[idx], 1);
            inserted_bwd += 1;
        }
    }

    let mut p_sum = NeumaierSum::new();
    let mut q_sum = NeumaierSum::new();
    let mut sq_diff = NeumaierSum::new();
    for i in 0..n {
        let ai = a_cnt[i] as f64;
        let di = d_cnt[i] as f64;
        p_sum.add(ai);
        q_sum.add(di);
        let diff = ai - di;
        sq_diff.add(diff * diff);
    }

    let nf = n as f64;
    let sum_ri2: f64 = groups
        .iter()
        .map(|&(gs, ge)| {
            let sz = (ge - gs) as f64;
            sz * sz
        })
        .sum();
    let denom = nf * nf - sum_ri2;
    let pq_diff = p_sum.sum() - q_sum.sum();
    let d_stat = (pq_diff / denom).clamp(-1.0, 1.0);

    let s_var = sq_diff.sum() - (pq_diff * pq_diff) / nf;
    let p_value = if s_var <= 0.0 {
        match alt {
            Alternative::TwoSided => {
                if pq_diff == 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Alternative::Greater => {
                if pq_diff > 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
            Alternative::Less => {
                if pq_diff < 0.0 {
                    0.0
                } else {
                    1.0
                }
            }
        }
    } else {
        let z = pq_diff / (4.0 * s_var).sqrt();
        let norm = Normal::standard();
        symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt)
    };

    Ok(HypothesisTest {
        test_name: "Somers' D test".to_owned(),
        statistic: d_stat,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(d_stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Chatterjee's (2021) rank correlation coefficient $\xi_n(X, Y)$ and asymptotic test of
/// independence (matching `scipy.stats.chatterjeexi`).
///
/// Uses Chatterjee's exact tie-aware formula (Equation 1.2) and general asymptotic variance
/// $\tau_n^2$ (Theorem 2.2), testing $H_0$: $X$ and $Y$ are independent against
/// $H_1$: $Y$ is a measurable function of $X$ (`Alternative::Greater`).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`,
/// [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::NonFiniteInput`] on
/// non-finite values, or [`SoError::InvalidInput`] if `y` is constant.
pub fn chatterjee_xi(x: &[f64], y: &[f64]) -> SoResult<HypothesisTest> {
    validate_same_len_finite("chatterjee_xi", "x", x, "y", y, 2)?;
    let n = x.len();
    let nf = n as f64;

    // Rearrange y by x ascending (stable sort matching SciPy argsort).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let y_ord: Vec<f64> = order.iter().map(|&i| y[i]).collect();

    // r_i = #{j: y_j <= y_i} (max rank of y_ord); l_i = #{j: y_j >= y_i} (max rank of -y_ord).
    let r = rank_data(&y_ord, TieMethod::Max)?;
    let neg_y: Vec<f64> = y_ord.iter().map(|&v| -v).collect();
    let l = rank_data(&neg_y, TieMethod::Max)?;

    let mut den_sum = NeumaierSum::new();
    for &li in &l {
        den_sum.add(li * (nf - li));
    }
    let den = 2.0 * den_sum.sum();
    if den <= 0.0 {
        return Err(SoError::InvalidInput(
            "chatterjee_xi is undefined when y is constant".to_owned(),
        ));
    }

    let mut num_sum = NeumaierSum::new();
    for w in r.windows(2) {
        num_sum.add((w[1] - w[0]).abs());
    }
    let xi = 1.0 - nf * num_sum.sum() / den;

    // General tie-aware asymptotic variance tau_n^2 (Chatterjee 2021 Theorem 2.2 / SciPy _xi_std).
    let mut u = r;
    u.sort_unstable_by(f64::total_cmp);
    let mut an = NeumaierSum::new();
    let mut bn = NeumaierSum::new();
    let mut cn = NeumaierSum::new();
    let mut v_cum = 0.0_f64;
    for (idx, &ui) in u.iter().enumerate() {
        let i = (idx + 1) as f64;
        v_cum += ui;
        let coeff = 2.0 * nf - 2.0 * i + 1.0;
        an.add(coeff * ui * ui);
        let term_b = v_cum + (nf - i) * ui;
        bn.add(term_b * term_b);
        cn.add(coeff * ui);
    }
    let an_v = an.sum() / nf.powi(4);
    let bn_v = bn.sum() / nf.powi(5);
    let cn_v = cn.sum() / nf.powi(3);
    let dn_v = den_sum.sum() / nf.powi(3);
    let tau2 = ((an_v - 2.0 * bn_v + cn_v * cn_v) / (dn_v * dn_v)).max(0.0);
    let se = (tau2 / nf).sqrt();

    let p_value = if se > 0.0 && se.is_finite() {
        norm_sf(xi / se).clamp(0.0, 1.0)
    } else if xi > 0.0 {
        0.0
    } else {
        1.0
    };

    Ok(HypothesisTest {
        test_name: "Chatterjee xi correlation test".to_owned(),
        statistic: xi,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(xi),
        null_value: Some(0.0),
        conf_int: None,
    })
}

// ============================================================================
// 6. 2x2 Odds Ratio, Relative Risk, Proportion CIs, Proportion Z-test & TOST
// ============================================================================

/// Sample odds ratio and Woolf log-scale inference for a $2 \times 2$ contingency table,
/// returned by [`odds_ratio_2x2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OddsRatioResult {
    /// Sample odds ratio $(a d) / (b c)$ (or `f64::INFINITY` if $b c = 0$ and $a d > 0$).
    pub odds_ratio: f64,
    /// Log odds ratio (Haldane–Anscombe $+0.5$-adjusted if any cell is zero).
    pub log_odds_ratio: f64,
    /// Woolf asymptotic standard error of $\ln(\widehat{\mathrm{OR}})$.
    pub log_se: f64,
    /// Two-sided Wald $z$-statistic on the log-OR scale.
    pub z_stat: f64,
    /// Two-sided Wald $p$-value testing $H_0: \mathrm{OR} = 1$.
    pub p_value: f64,
    /// $(1 - \alpha)$ Woolf confidence interval for the odds ratio.
    pub conf_int: ConfInt,
}

/// Sample odds ratio and $(1 - \alpha)$ Woolf confidence interval for a $2 \times 2$ table
/// `[[a, b], [c, d]]` (matching `scipy.stats.contingency.odds_ratio(..., kind='sample')`
/// and `statsmodels.stats.contingency_tables.Table2x2`).
///
/// Applies the standard Haldane–Anscombe $+0.5$ adjustment to log-OR / Woolf SE when any
/// cell count is zero so inference remains finite.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `alpha` is outside `(0, 1)` or any row/column
/// marginal sum is zero.
pub fn odds_ratio_2x2(table: [[u64; 2]; 2], alpha: f64) -> SoResult<OddsRatioResult> {
    validate_alpha("alpha", alpha)?;
    let [[a, b], [c, d]] = table;
    if a + b == 0 || c + d == 0 || a + c == 0 || b + d == 0 {
        return Err(SoError::InvalidInput(
            "odds_ratio_2x2 requires all row and column marginals to be strictly positive"
                .to_owned(),
        ));
    }

    let af = a as f64;
    let bf = b as f64;
    let cf = c as f64;
    let df = d as f64;
    let odds_ratio = if b == 0 || c == 0 {
        if a == 0 || d == 0 { 0.0 } else { f64::INFINITY }
    } else {
        (af * df) / (bf * cf)
    };

    let (aa, bb, cc, dd) = if a == 0 || b == 0 || c == 0 || d == 0 {
        (af + 0.5, bf + 0.5, cf + 0.5, df + 0.5)
    } else {
        (af, bf, cf, df)
    };
    let log_odds_ratio = ((aa * dd) / (bb * cc)).ln();
    let log_se = (1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd).sqrt();
    let z_stat = log_odds_ratio / log_se;
    let p_value = (2.0 * norm_sf(z_stat.abs())).clamp(0.0, 1.0);

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let ci_lo = (log_odds_ratio - z_crit * log_se).exp();
    let ci_hi = (log_odds_ratio + z_crit * log_se).exp();
    let conf_int = ConfInt::new(ci_lo, ci_hi, 1.0 - alpha)?;

    Ok(OddsRatioResult {
        odds_ratio,
        log_odds_ratio,
        log_se,
        z_stat,
        p_value,
        conf_int,
    })
}

/// Relative risk (risk ratio) and Katz log-scale inference returned by [`relative_risk_2x2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelativeRiskResult {
    /// Sample relative risk $(k_1 / n_1) / (k_2 / n_2)$.
    pub relative_risk: f64,
    /// Incidence proportion in the exposed group $k_1 / n_1$.
    pub exposed_risk: f64,
    /// Incidence proportion in the control group $k_2 / n_2$.
    pub control_risk: f64,
    /// Katz asymptotic standard error of $\ln(\widehat{\mathrm{RR}})$.
    pub log_se: f64,
    /// Two-sided Wald $z$-statistic on the log-RR scale.
    pub z_stat: f64,
    /// Two-sided Wald $p$-value testing $H_0: \mathrm{RR} = 1$.
    pub p_value: f64,
    /// $(1 - \alpha)$ Katz confidence interval for the relative risk.
    pub conf_int: ConfInt,
}

/// Sample relative risk and $(1 - \alpha)$ Katz confidence interval
/// (matching `scipy.stats.contingency.relative_risk`).
///
/// Applies Haldane $+0.5$ continuity adjustment on the log-RR scale when `exposed_cases`
/// or `control_cases` is `0` or equals its group total.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `alpha` is outside `(0, 1)`, either total is zero,
/// cases exceed totals, or both groups have zero cases.
pub fn relative_risk_2x2(
    exposed_cases: u64,
    exposed_total: u64,
    control_cases: u64,
    control_total: u64,
    alpha: f64,
) -> SoResult<RelativeRiskResult> {
    validate_alpha("alpha", alpha)?;
    if exposed_total == 0 || control_total == 0 {
        return Err(SoError::InvalidInput(
            "relative_risk_2x2 requires exposed_total >= 1 and control_total >= 1".to_owned(),
        ));
    }
    if exposed_cases > exposed_total || control_cases > control_total {
        return Err(SoError::InvalidInput(
            "relative_risk_2x2: case counts cannot exceed group totals".to_owned(),
        ));
    }
    if exposed_cases == 0 && control_cases == 0 {
        return Err(SoError::InvalidInput(
            "relative_risk_2x2 is undefined when both groups have 0 cases".to_owned(),
        ));
    }

    let exposed_risk = (exposed_cases as f64) / (exposed_total as f64);
    let control_risk = (control_cases as f64) / (control_total as f64);
    let relative_risk = if control_cases == 0 {
        f64::INFINITY
    } else {
        exposed_risk / control_risk
    };

    let (k1, n1, k2, n2) = if exposed_cases == 0
        || control_cases == 0
        || exposed_cases == exposed_total
        || control_cases == control_total
    {
        (
            (exposed_cases as f64) + 0.5,
            (exposed_total as f64) + 1.0,
            (control_cases as f64) + 0.5,
            (control_total as f64) + 1.0,
        )
    } else {
        (
            exposed_cases as f64,
            exposed_total as f64,
            control_cases as f64,
            control_total as f64,
        )
    };

    let log_rr = ((k1 / n1) / (k2 / n2)).ln();
    let log_se = (1.0 / k1 - 1.0 / n1 + 1.0 / k2 - 1.0 / n2).max(0.0).sqrt();
    let z_stat = if log_se > 0.0 { log_rr / log_se } else { 0.0 };
    let p_value = (2.0 * norm_sf(z_stat.abs())).clamp(0.0, 1.0);

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let ci_lo = (log_rr - z_crit * log_se).exp();
    let ci_hi = (log_rr + z_crit * log_se).exp();
    let conf_int = ConfInt::new(ci_lo, ci_hi, 1.0 - alpha)?;

    Ok(RelativeRiskResult {
        relative_risk,
        exposed_risk,
        control_risk,
        log_se,
        z_stat,
        p_value,
        conf_int,
    })
}

/// Confidence interval construction method for a binomial proportion in [`proportion_confint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PropCiMethod {
    /// Asymptotic Wald normal interval $\hat{p} \pm z_{1-\alpha/2}\sqrt{\hat{p}(1-\hat{p})/n}$.
    Normal,
    /// Wilson (1927) score interval.
    #[default]
    Wilson,
    /// Agresti–Coull (1998) adjusted Wald interval.
    AgrestiCoull,
    /// Exact Clopper–Pearson (1934) Beta-quantile interval.
    Beta,
    /// Bayesian Jeffreys ($\operatorname{Beta}(1/2, 1/2)$) equal-tailed credible interval.
    Jeffreys,
}

/// Binomial proportion $(1 - \alpha)$ confidence interval for `count` successes out of
/// `nobs` trials (matching `statsmodels.stats.proportion.proportion_confint`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `nobs == 0`, `count > nobs`, or `alpha` is outside `(0, 1)`.
pub fn proportion_confint(
    count: u64,
    nobs: u64,
    alpha: f64,
    method: PropCiMethod,
) -> SoResult<ConfInt> {
    validate_alpha("alpha", alpha)?;
    if nobs == 0 {
        return Err(SoError::InvalidInput(
            "proportion_confint requires nobs >= 1".to_owned(),
        ));
    }
    if count > nobs {
        return Err(SoError::InvalidInput(format!(
            "proportion_confint: count ({count}) cannot exceed nobs ({nobs})"
        )));
    }

    let k = count as f64;
    let n = nobs as f64;
    let p_hat = k / n;
    let half_alpha = 0.5 * alpha;

    let (lo, hi) = match method {
        PropCiMethod::Normal => {
            let z = norm_isf(half_alpha);
            let half = z * (p_hat * (1.0 - p_hat) / n).sqrt();
            (
                (p_hat - half).clamp(0.0, 1.0),
                (p_hat + half).clamp(0.0, 1.0),
            )
        }
        PropCiMethod::Wilson => {
            let z = norm_isf(half_alpha);
            let z2 = z * z;
            let denom = 1.0 + z2 / n;
            let center = (p_hat + z2 / (2.0 * n)) / denom;
            let half = z * (p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)).sqrt() / denom;
            (
                (center - half).clamp(0.0, 1.0),
                (center + half).clamp(0.0, 1.0),
            )
        }
        PropCiMethod::AgrestiCoull => {
            let z = norm_isf(half_alpha);
            let z2 = z * z;
            let n_adj = n + z2;
            let p_adj = (k + 0.5 * z2) / n_adj;
            let half = z * (p_adj * (1.0 - p_adj) / n_adj).sqrt();
            (
                (p_adj - half).clamp(0.0, 1.0),
                (p_adj + half).clamp(0.0, 1.0),
            )
        }
        PropCiMethod::Beta => {
            let lo = if count == 0 {
                0.0
            } else {
                betaincinv(k, n - k + 1.0, half_alpha)
            };
            let hi = if count == nobs {
                1.0
            } else {
                betainccinv(k + 1.0, n - k, half_alpha)
            };
            (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0))
        }
        PropCiMethod::Jeffreys => {
            let lo = betaincinv(k + 0.5, n - k + 0.5, half_alpha);
            let hi = betainccinv(k + 0.5, n - k + 0.5, half_alpha);
            (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0))
        }
    };

    ConfInt::new(lo, hi, 1.0 - alpha)
}

/// One-sample or two-sample asymptotic normal $z$-test for proportions
/// (matching `statsmodels.stats.proportion.proportions_ztest`).
///
/// - When `count.len() == 1`, tests $H_0: p = p_0$ (requiring `value = Some(p0)`).
/// - When `count.len() == 2`, tests $H_0: p_1 - p_2 = \delta_0$ (`value` defaults to `0.0`)
///   using the pooled proportion variance estimator.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `count.len() != nobs.len()`, or
/// [`SoError::InvalidInput`] if sample count is not 1 or 2, any `nobs[i] == 0`,
/// `count[i] > nobs[i]`, `value` is missing for 1-sample or non-finite, or the
/// null variance is zero.
pub fn proportions_ztest(
    count: &[u64],
    nobs: &[u64],
    value: Option<f64>,
    alt: Alternative,
) -> SoResult<HypothesisTest> {
    if count.len() != nobs.len() {
        return Err(SoError::DimensionMismatch {
            context: "proportions_ztest".to_owned(),
            expected: count.len(),
            actual: nobs.len(),
        });
    }
    if count.len() != 1 && count.len() != 2 {
        return Err(SoError::InvalidInput(format!(
            "proportions_ztest supports 1 or 2 samples, got {}",
            count.len()
        )));
    }
    for (idx, (&c, &n)) in count.iter().zip(nobs.iter()).enumerate() {
        if n == 0 {
            return Err(SoError::InvalidInput(format!(
                "proportions_ztest: nobs[{idx}] must be >= 1"
            )));
        }
        if c > n {
            return Err(SoError::InvalidInput(format!(
                "proportions_ztest: count[{idx}] ({c}) exceeds nobs[{idx}] ({n})"
            )));
        }
    }

    let (diff, null_val, estimate, var, name) = if count.len() == 1 {
        let p0 = value.ok_or_else(|| {
            SoError::InvalidInput(
                "proportions_ztest requires `value` (p0) for a 1-sample test".to_owned(),
            )
        })?;
        validate_finite_scalar("value", p0)?;
        let p_hat = (count[0] as f64) / (nobs[0] as f64);
        let var = p_hat * (1.0 - p_hat) / (nobs[0] as f64);
        (p_hat - p0, p0, p_hat, var, "One-sample proportions z-test")
    } else {
        let delta0 = value.unwrap_or(0.0);
        validate_finite_scalar("value", delta0)?;
        let n1 = nobs[0] as f64;
        let n2 = nobs[1] as f64;
        let p1 = (count[0] as f64) / n1;
        let p2 = (count[1] as f64) / n2;
        let p_pool = ((count[0] + count[1]) as f64) / (n1 + n2);
        let var = p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2);
        (
            p1 - p2 - delta0,
            delta0,
            p1 - p2,
            var,
            "Two-sample proportions z-test",
        )
    };

    if var <= 0.0 || !var.is_finite() {
        return Err(SoError::InvalidInput(
            "proportions_ztest: pooled proportion variance is zero".to_owned(),
        ));
    }

    let z = diff / var.sqrt();
    let norm = Normal::standard();
    let p_value = symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt);

    Ok(HypothesisTest {
        test_name: name.to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(estimate),
        null_value: Some(null_val),
        conf_int: None,
    })
}

/// Result of Two One-Sided Tests (TOST) for two-sample mean equivalence,
/// returned by [`tost_ind`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TostResult {
    /// Overall equivalence $p$-value $\max(p_{\text{lower}}, p_{\text{upper}})$.
    pub p_value: f64,
    /// Lower-bound test $H_{0,\mathrm{low}}: \mu_x - \mu_y \le \mathrm{low}$ vs $H_1: \mu_x - \mu_y > \mathrm{low}$.
    pub lower_test: HypothesisTest,
    /// Upper-bound test $H_{0,\mathrm{high}}: \mu_x - \mu_y \ge \mathrm{high}$ vs $H_1: \mu_x - \mu_y < \mathrm{high}$.
    pub upper_test: HypothesisTest,
    /// Observed difference in sample means $\bar{x} - \bar{y}$.
    pub mean_diff: f64,
    /// Lower equivalence margin.
    pub low: f64,
    /// Upper equivalence margin.
    pub high: f64,
}

/// Two One-Sided Tests (TOST) for independent two-sample equivalence
/// $H_1: \mathrm{low} < \mu_x - \mu_y < \mathrm{high}$
/// (matching `statsmodels.stats.weightstats.ttost_ind`).
///
/// Uses Student pooled variance when `equal_var = true` and Welch–Satterthwaite
/// unequal-variance degrees of freedom when `equal_var = false`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 observations,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `low >= high` or the combined standard error is zero.
pub fn tost_ind(
    x: &[f64],
    y: &[f64],
    low: f64,
    high: f64,
    equal_var: bool,
) -> SoResult<TostResult> {
    validate_min_len_finite("tost_ind", "x", x, 2)?;
    validate_min_len_finite("tost_ind", "y", y, 2)?;
    validate_finite_scalar("low", low)?;
    validate_finite_scalar("high", high)?;
    if low >= high {
        return Err(SoError::InvalidInput(format!(
            "tost_ind requires low < high, got [{low}, {high}]"
        )));
    }

    let n1 = x.len() as f64;
    let n2 = y.len() as f64;
    let (m1, sse1) = mean_and_sse(x);
    let (m2, sse2) = mean_and_sse(y);
    let v1 = sse1 / (n1 - 1.0);
    let v2 = sse2 / (n2 - 1.0);
    let diff = m1 - m2;

    let (se, df) = if equal_var {
        let df_p = n1 + n2 - 2.0;
        let sp2 = (sse1 + sse2) / df_p;
        ((sp2 * (1.0 / n1 + 1.0 / n2)).sqrt(), df_p)
    } else {
        let s1 = v1 / n1;
        let s2 = v2 / n2;
        let sum_s = s1 + s2;
        let df_w = if sum_s > 0.0 {
            (sum_s * sum_s) / ((s1 * s1) / (n1 - 1.0) + (s2 * s2) / (n2 - 1.0))
        } else {
            0.0
        };
        (sum_s.sqrt(), df_w)
    };

    if se <= 0.0 || !se.is_finite() || df <= 0.0 {
        return Err(SoError::InvalidInput(
            "tost_ind: combined standard error is zero".to_owned(),
        ));
    }

    let dist = StudentT::new(df)?;
    let t_low = (diff - low) / se;
    let p_low = dist.sf(t_low).clamp(0.0, 1.0);
    let t_high = (diff - high) / se;
    let p_high = dist.cdf(t_high).clamp(0.0, 1.0);
    let p_value = p_low.max(p_high);

    let lower_test = HypothesisTest {
        test_name: "TOST lower-bound t-test".to_owned(),
        statistic: t_low,
        p_value: p_low,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: Some(diff),
        null_value: Some(low),
        conf_int: None,
    };
    let upper_test = HypothesisTest {
        test_name: "TOST upper-bound t-test".to_owned(),
        statistic: t_high,
        p_value: p_high,
        df: Some(df),
        alternative: Alternative::Less,
        estimate: Some(diff),
        null_value: Some(high),
        conf_int: None,
    };

    Ok(TostResult {
        p_value,
        lower_test,
        upper_test,
        mean_diff: diff,
        low,
        high,
    })
}
