//! Nonparametric rank-based, sign, runs, contingency-table, and exact discrete hypothesis tests.
//!
//! Includes exact-DP + tie-corrected asymptotic Mann–Whitney $U$ and Wilcoxon signed-rank
//! (`Wilcox` / `Pratt`), Kruskal–Wallis, Friedman, Brunner–Munzel, Mood's median test,
//! exact sign test, Wald–Wolfowitz runs test, $\chi^2$ goodness-of-fit, $\chi^2$ + Yates +
//! $G$-test contingency analysis, Fisher's exact $2 \times 2$ test, McNemar's test,
//! Cochran's $Q$, and exact Binomial test with Clopper–Pearson confidence intervals.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_finite_slice,
    validate_non_empty, validate_probability,
};
use so_dist::{
    Binomial, ChiSquared, ContinuousDist, DiscreteDist, Hypergeometric, Normal, StudentT,
};
use so_linalg::{Mat, MatRef, validate_finite_mat};
use so_special::{NeumaierSum, betaincinv, logsumexp};

use crate::descriptive::{
    QuantileMethod, mean_unchecked, quantile_sorted_unchecked, rank_average_and_tie_sum,
    sorted_finite, validate_finite_scalar, validate_min_len_finite, validate_non_empty_finite,
    validate_same_len_finite,
};
use crate::parametric::validate_groups;

/// Handling of zero differences ($d_i = 0$) in [`wilcoxon_signed_rank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WilcoxonZeroMethod {
    /// Discard all zero differences before ranking (classical Wilcoxon / SciPy default).
    #[default]
    Wilcox,
    /// Retain zero differences when ranking $|d_i|$, then drop zero ranks from $W^+/W^-$.
    Pratt,
}

/// Complete contingency-table test summary returned by [`chi2_contingency`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContingencyResult {
    /// Pearson's $\chi^2$ test of independence (with optional Yates correction on $2 \times 2$).
    pub pearson: HypothesisTest,
    /// Log-likelihood ratio $G$-test of independence.
    pub g_test: HypothesisTest,
    /// Expected cell frequencies $E_{ij} = R_i C_j / N$ under independence (row-major `nrows x ncols`).
    pub expected: Vec<f64>,
    /// Number of rows $r$.
    pub nrows: usize,
    /// Number of columns $c$.
    pub ncols: usize,
    /// Cramér's $V = \sqrt{\chi^2 / (N \cdot \min(r - 1, c - 1))} \in [0, 1]$.
    pub cramers_v: f64,
}

/// Exact DP distribution for the Mann–Whitney $U$ statistic without ties.
fn mann_whitney_exact_p(n1: usize, n2: usize, u1: usize, alt: Alternative) -> f64 {
    let rows = n1.min(n2);
    let cols = n1.max(n2);
    let mut prev_row: Vec<Vec<f64>> = (0..=cols).map(|_| vec![1.0_f64]).collect();

    for r in 1..=rows {
        let mut curr_row: Vec<Vec<f64>> = Vec::with_capacity(cols + 1);
        curr_row.push(vec![1.0_f64]);
        for c in 1..=cols {
            let max_u = r * c;
            let mut cell = vec![0.0_f64; max_u + 1];
            let denom = (r + c) as f64;
            let w_r = (r as f64) / denom;
            let w_c = (c as f64) / denom;
            for (u, &p) in prev_row[c].iter().enumerate() {
                cell[u + c] += w_r * p;
            }
            for (u, &p) in curr_row[c - 1].iter().enumerate() {
                cell[u] += w_c * p;
            }
            curr_row.push(cell);
        }
        prev_row = curr_row;
    }

    let dist = &prev_row[cols];
    let u_clamped = u1.min(dist.len() - 1);
    let p_less: f64 = dist[..=u_clamped].iter().sum();
    let p_greater: f64 = dist[u_clamped..].iter().sum();
    match alt {
        Alternative::Less => p_less.clamp(0.0, 1.0),
        Alternative::Greater => p_greater.clamp(0.0, 1.0),
        Alternative::TwoSided => (2.0 * p_less.min(p_greater)).clamp(0.0, 1.0),
    }
}

/// Mann–Whitney $U$ (Wilcoxon rank-sum) two-sample test of stochastic dominance
/// (matching `scipy.stats.mannwhitneyu`).
///
/// Automatically computes exact permutation probabilities via DP when there are no ties
/// and $n_1 n_2 \le 1600$, and falls back to the tie-corrected asymptotic normal
/// approximation with optional continuity correction (`0.5`) otherwise.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample is empty, or
/// [`SoError::NonFiniteInput`] on non-finite observations.
pub fn mann_whitney_u(
    x: &[f64],
    y: &[f64],
    alt: Alternative,
    continuity: bool,
) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_non_empty_finite("y", y)?;
    let n1 = x.len();
    let n2 = y.len();
    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let n_tot = (n1 + n2) as f64;

    let mut pooled = Vec::with_capacity(n1 + n2);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let (ranks, tie_sum) = rank_average_and_tie_sum(&pooled);

    let r1 = NeumaierSum::from_slice(&ranks[..n1]).sum();
    let u1 = (r1 - 0.5 * nf1 * (nf1 + 1.0)).clamp(0.0, nf1 * nf2);

    let p_value = if tie_sum == 0.0 && n1.saturating_mul(n2) <= 1600 {
        mann_whitney_exact_p(n1, n2, u1.round() as usize, alt)
    } else {
        let mu = 0.5 * nf1 * nf2;
        let tie_adj = if n_tot > 1.0 {
            tie_sum / (n_tot * (n_tot - 1.0))
        } else {
            0.0
        };
        let var_u = (nf1 * nf2 / 12.0) * (n_tot + 1.0 - tie_adj);
        if var_u <= 0.0 {
            1.0
        } else {
            let sd = var_u.sqrt();
            let cc = if continuity { 0.5 } else { 0.0 };
            let norm = Normal::standard();
            match alt {
                Alternative::TwoSided => {
                    let z = ((u1 - mu).abs() - cc).max(0.0) / sd;
                    (2.0 * norm.sf(z)).clamp(0.0, 1.0)
                }
                Alternative::Greater => norm.sf((u1 - mu - cc) / sd).clamp(0.0, 1.0),
                Alternative::Less => norm.cdf((u1 - mu + cc) / sd).clamp(0.0, 1.0),
            }
        }
    };

    Ok(HypothesisTest {
        test_name: "Mann-Whitney U test".to_owned(),
        statistic: u1,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(u1 / (nf1 * nf2)),
        null_value: Some(0.5),
        conf_int: None,
    })
}

/// Exact DP distribution for the untied Wilcoxon signed-rank sum $W^+ \in [0, n(n+1)/2]$.
fn wilcoxon_exact_p(n: usize, w_plus: usize, alt: Alternative) -> f64 {
    let mut dp = vec![1.0_f64];
    for k in 1..=n {
        let mut next = vec![0.0_f64; dp.len() + k];
        for (w, &p) in dp.iter().enumerate() {
            let hp = 0.5 * p;
            next[w] += hp;
            next[w + k] += hp;
        }
        dp = next;
    }
    let idx = w_plus.min(dp.len() - 1);
    let p_less: f64 = dp[..=idx].iter().sum();
    let p_greater: f64 = dp[idx..].iter().sum();
    match alt {
        Alternative::Less => p_less.clamp(0.0, 1.0),
        Alternative::Greater => p_greater.clamp(0.0, 1.0),
        Alternative::TwoSided => (2.0 * p_less.min(p_greater)).clamp(0.0, 1.0),
    }
}

/// Wilcoxon signed-rank test on a single sample `x` (or paired differences `x - y`)
/// supporting both `Wilcox` and `Pratt` zero-handling methods (matching `scipy.stats.wilcoxon`).
///
/// Uses exact subset-sum DP when `zero_method == Wilcox`, there are no ties among
/// nonzero $|d_i|$, and $n_r \le 50$; otherwise uses the tie-corrected asymptotic normal
/// approximation.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if paired lengths differ,
/// [`SoError::InsufficientObservations`] if empty, [`SoError::NonFiniteInput`] on non-finite
/// values, or [`SoError::InvalidInput`] if all differences are zero.
pub fn wilcoxon_signed_rank(
    x: &[f64],
    y: Option<&[f64]>,
    alt: Alternative,
    zero_method: WilcoxonZeroMethod,
    continuity: bool,
) -> SoResult<HypothesisTest> {
    let diffs: Vec<f64> = match y {
        Some(ys) => {
            validate_same_len_finite("wilcoxon_signed_rank", "x", x, "y", ys, 1)?;
            x.iter().zip(ys.iter()).map(|(&a, &b)| a - b).collect()
        }
        None => {
            validate_non_empty_finite("x", x)?;
            x.to_vec()
        }
    };

    let n_zero = diffs.iter().filter(|&&d| d == 0.0).count();
    let n_nonzero = diffs.len() - n_zero;
    if n_nonzero == 0 {
        return Err(SoError::InvalidInput(
            "wilcoxon_signed_rank: all differences are zero".to_owned(),
        ));
    }

    let (w_plus, w_minus, mu, var_w, exact_eligible) = match zero_method {
        WilcoxonZeroMethod::Wilcox => {
            let nz: Vec<f64> = diffs.iter().copied().filter(|&d| d != 0.0).collect();
            let abs_nz: Vec<f64> = nz.iter().map(|&d| d.abs()).collect();
            let (ranks, tie_sum) = rank_average_and_tie_sum(&abs_nz);
            let mut wp = NeumaierSum::new();
            let mut wm = NeumaierSum::new();
            for (&d, &r) in nz.iter().zip(ranks.iter()) {
                if d > 0.0 {
                    wp.add(r);
                } else {
                    wm.add(r);
                }
            }
            let nr = nz.len() as f64;
            let mu = 0.25 * nr * (nr + 1.0);
            let var_w = (nr * (nr + 1.0) * (2.0 * nr + 1.0) - 0.5 * tie_sum) / 24.0;
            (
                wp.sum(),
                wm.sum(),
                mu,
                var_w,
                tie_sum == 0.0 && nz.len() <= 50,
            )
        }
        WilcoxonZeroMethod::Pratt => {
            let abs_all: Vec<f64> = diffs.iter().map(|&d| d.abs()).collect();
            let (ranks, total_tie_sum) = rank_average_and_tie_sum(&abs_all);
            let nz_f = n_zero as f64;
            let zero_tie_term = if n_zero > 1 {
                nz_f * nz_f * nz_f - nz_f
            } else {
                0.0
            };
            let nonzero_tie_sum = (total_tie_sum - zero_tie_term).max(0.0);
            let mut wp = NeumaierSum::new();
            let mut wm = NeumaierSum::new();
            for (&d, &r) in diffs.iter().zip(ranks.iter()) {
                if d > 0.0 {
                    wp.add(r);
                } else if d < 0.0 {
                    wm.add(r);
                }
            }
            let n = diffs.len() as f64;
            let mu = 0.25 * (n * (n + 1.0) - nz_f * (nz_f + 1.0));
            let var_w = (n * (n + 1.0) * (2.0 * n + 1.0)
                - nz_f * (nz_f + 1.0) * (2.0 * nz_f + 1.0)
                - 0.5 * nonzero_tie_sum)
                / 24.0;
            (wp.sum(), wm.sum(), mu, var_w, false)
        }
    };

    let p_value = if exact_eligible {
        wilcoxon_exact_p(n_nonzero, w_plus.round() as usize, alt)
    } else if var_w <= 0.0 {
        1.0
    } else {
        let sd = var_w.sqrt();
        let cc = if continuity { 0.5 } else { 0.0 };
        let norm = Normal::standard();
        match alt {
            Alternative::TwoSided => {
                let z = ((w_plus - mu).abs() - cc).max(0.0) / sd;
                (2.0 * norm.sf(z)).clamp(0.0, 1.0)
            }
            Alternative::Greater => norm.sf((w_plus - mu - cc) / sd).clamp(0.0, 1.0),
            Alternative::Less => norm.cdf((w_plus - mu + cc) / sd).clamp(0.0, 1.0),
        }
    };

    let statistic = match alt {
        Alternative::TwoSided => w_plus.min(w_minus),
        Alternative::Greater | Alternative::Less => w_plus,
    };

    Ok(HypothesisTest {
        test_name: "Wilcoxon signed-rank test".to_owned(),
        statistic,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(w_plus),
        null_value: Some(mu),
        conf_int: None,
    })
}

/// Kruskal–Wallis $H$-test for $k \ge 2$ independent samples with exact tie correction
/// (matching `scipy.stats.kruskal` and R `kruskal.test`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or any group is empty,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if
/// all pooled observations are identical.
pub fn kruskal_wallis(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let total_n = validate_groups("kruskal_wallis", groups, 2, 1)?;
    let k = groups.len();
    let mut pooled = Vec::with_capacity(total_n);
    for g in groups {
        pooled.extend_from_slice(g);
    }

    let (ranks, tie_sum) = rank_average_and_tie_sum(&pooled);
    let nf = total_n as f64;
    let denom_tie = nf * nf * nf - nf;
    if denom_tie <= 0.0 || tie_sum >= denom_tie {
        return Err(SoError::InvalidInput(
            "kruskal_wallis: all observations are identical".to_owned(),
        ));
    }

    let mut offset = 0usize;
    let mut sum_r2_over_n = NeumaierSum::new();
    for g in groups {
        let len = g.len();
        let r_i = NeumaierSum::from_slice(&ranks[offset..offset + len]).sum();
        sum_r2_over_n.add((r_i * r_i) / (len as f64));
        offset += len;
    }

    let h_raw = (12.0 / (nf * (nf + 1.0))) * sum_r2_over_n.sum() - 3.0 * (nf + 1.0);
    let tie_corr = 1.0 - tie_sum / denom_tie;
    let h = (h_raw / tie_corr).max(0.0);
    let df = (k - 1) as f64;
    let p_value = ChiSquared::new(df)?.sf(h).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Kruskal-Wallis H-test".to_owned(),
        statistic: h,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Friedman repeated-measures rank test on an $n \times k$ block matrix ($n$ blocks in rows,
/// $k \ge 2$ treatments in columns) with exact within-block tie correction
/// (matching `scipy.stats.friedmanchisquare` and R `friedman.test`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `blocks.nrows() < 1` or `blocks.ncols() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if every
/// block has identical values across all treatments.
pub fn friedman_test(blocks: MatRef<'_, f64>) -> SoResult<HypothesisTest> {
    let n = blocks.nrows();
    let k = blocks.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "friedman_test blocks".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "friedman_test treatments".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("blocks", blocks)?;

    let mut col_rank_sums = vec![0.0_f64; k];
    let mut row_buf = vec![0.0_f64; k];
    let mut tie_sum = 0.0_f64;
    for i in 0..n {
        for (j, slot) in row_buf.iter_mut().enumerate() {
            *slot = blocks[(i, j)];
        }
        let (ranks, row_ties) = rank_average_and_tie_sum(&row_buf);
        tie_sum += row_ties;
        for (acc, &r) in col_rank_sums.iter_mut().zip(ranks.iter()) {
            *acc += r;
        }
    }

    let nf = n as f64;
    let kf = k as f64;
    let denom = nf * kf * (kf * kf - 1.0) - tie_sum;
    if denom <= 0.0 {
        return Err(SoError::InvalidInput(
            "friedman_test: all treatments are tied within every block".to_owned(),
        ));
    }

    let expected_sum = 0.5 * nf * (kf + 1.0);
    let mut ss = NeumaierSum::new();
    for &rj in &col_rank_sums {
        let d = rj - expected_sum;
        ss.add(d * d);
    }
    let q_stat = (12.0 * (kf - 1.0) * ss.sum() / denom).max(0.0);
    let df = kf - 1.0;
    let p_value = ChiSquared::new(df)?.sf(q_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Friedman rank test".to_owned(),
        statistic: q_stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Brunner–Munzel (2000) rank-based test of stochastic equality
/// $H_0: P(X < Y) + \frac{1}{2}P(X = Y) = \frac{1}{2}$ without assuming equal shapes
/// or variances (matching `scipy.stats.brunnermunzel`).
///
/// `estimate` reports the stochastic dominance probability $\hat{p} = \hat{P}(X < Y) + \frac{1}{2}\hat{P}(X = Y)$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if either sample has fewer than 2 observations,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn brunner_munzel(x: &[f64], y: &[f64], alt: Alternative) -> SoResult<HypothesisTest> {
    validate_min_len_finite("brunner_munzel", "x", x, 2)?;
    validate_min_len_finite("brunner_munzel", "y", y, 2)?;
    let n1 = x.len();
    let n2 = y.len();
    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let n_tot = nf1 + nf2;

    let mut pooled = Vec::with_capacity(n1 + n2);
    pooled.extend_from_slice(x);
    pooled.extend_from_slice(y);
    let (pooled_ranks, _) = rank_average_and_tie_sum(&pooled);
    let (rx_in, _) = rank_average_and_tie_sum(x);
    let (ry_in, _) = rank_average_and_tie_sum(y);

    let r1 = &pooled_ranks[..n1];
    let r2 = &pooled_ranks[n1..];
    let mean_r1 = mean_unchecked(r1);
    let mean_r2 = mean_unchecked(r2);
    let p_hat = ((mean_r2 - mean_r1) / n_tot + 0.5).clamp(0.0, 1.0);

    let mut s1_sum = NeumaierSum::new();
    let c1 = mean_r1 - 0.5 * (nf1 + 1.0);
    for (&rp, &ri) in r1.iter().zip(rx_in.iter()) {
        let d = rp - ri - c1;
        s1_sum.add(d * d);
    }
    let s1_sq = s1_sum.sum() / (nf1 - 1.0);

    let mut s2_sum = NeumaierSum::new();
    let c2 = mean_r2 - 0.5 * (nf2 + 1.0);
    for (&rp, &ri) in r2.iter().zip(ry_in.iter()) {
        let d = rp - ri - c2;
        s2_sum.add(d * d);
    }
    let s2_sq = s2_sum.sum() / (nf2 - 1.0);

    let v1 = s1_sq / (nf1 * nf2 * nf2);
    let v2 = s2_sq / (nf2 * nf1 * nf1);
    let v_sum = v1 + v2;

    if v_sum <= 0.0 {
        let (stat, p_value) = if (mean_r2 - mean_r1).abs() == 0.0 {
            (0.0, 1.0)
        } else if mean_r2 > mean_r1 {
            let p = match alt {
                Alternative::TwoSided | Alternative::Less => 0.0,
                Alternative::Greater => 1.0,
            };
            (f64::INFINITY, p)
        } else {
            let p = match alt {
                Alternative::TwoSided | Alternative::Greater => 0.0,
                Alternative::Less => 1.0,
            };
            (f64::NEG_INFINITY, p)
        };
        return Ok(HypothesisTest {
            test_name: "Brunner-Munzel test".to_owned(),
            statistic: stat,
            p_value,
            df: None,
            alternative: alt,
            estimate: Some(p_hat),
            null_value: Some(0.5),
            conf_int: None,
        });
    }

    let w_stat = (mean_r2 - mean_r1) / (n_tot * v_sum.sqrt());
    let df = (v_sum * v_sum) / ((v1 * v1) / (nf1 - 1.0) + (v2 * v2) / (nf2 - 1.0));
    let dist = StudentT::new(df)?;
    // Positive w indicates Y >_st X (i.e. X <_st Y, matching scipy.stats.brunnermunzel).
    let p_value = match alt {
        Alternative::TwoSided => (2.0 * dist.sf(w_stat.abs())).clamp(0.0, 1.0),
        Alternative::Less => dist.sf(w_stat).clamp(0.0, 1.0),
        Alternative::Greater => dist.cdf(w_stat).clamp(0.0, 1.0),
    };

    Ok(HypothesisTest {
        test_name: "Brunner-Munzel test".to_owned(),
        statistic: w_stat,
        p_value,
        df: Some(df),
        alternative: alt,
        estimate: Some(p_hat),
        null_value: Some(0.5),
        conf_int: None,
    })
}

/// Mood's median test comparing $k \ge 2$ groups via the $2 \times k$ contingency table
/// of counts strictly above vs. at-or-below the grand median (matching `scipy.stats.median_test`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if $k < 2$ or any group is empty,
/// [`SoError::NonFiniteInput`] on non-finite entries, or [`SoError::InvalidInput`] if all
/// observations are identical (yielding an empty "above median" row).
pub fn mood_median_test(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let total_n = validate_groups("mood_median_test", groups, 2, 1)?;
    let mut pooled = Vec::with_capacity(total_n);
    for g in groups {
        pooled.extend_from_slice(g);
    }
    pooled.sort_unstable_by(f64::total_cmp);
    let grand_med = quantile_sorted_unchecked(&pooled, 0.5, QuantileMethod::R7);

    let k = groups.len();
    let mut table = Mat::<f64>::zeros(2, k);
    for (j, g) in groups.iter().enumerate() {
        let mut above = 0usize;
        for &v in *g {
            if v > grand_med {
                above += 1;
            }
        }
        table[(0, j)] = above as f64;
        table[(1, j)] = (g.len() - above) as f64;
    }

    let res = chi2_contingency(table.as_ref(), k == 2)?;
    let mut test = res.pearson;
    test.test_name = "Mood median test".to_owned();
    test.estimate = Some(grand_med);
    Ok(test)
}

/// Exact one-sample sign test of $H_0: \operatorname{median}(X) = \text{median0}$.
///
/// Drops exact ties ($x_i = \text{median0}$) and evaluates the exact Binomial($n, 0.5$) test.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x` is empty, [`SoError::NonFiniteInput`]
/// on non-finite input, or [`SoError::InvalidInput`] if all observations equal `median0`.
pub fn sign_test(x: &[f64], median0: f64, alt: Alternative) -> SoResult<HypothesisTest> {
    validate_non_empty_finite("x", x)?;
    validate_finite_scalar("median0", median0)?;
    let mut pos = 0u64;
    let mut neg = 0u64;
    for &v in x {
        if v > median0 {
            pos += 1;
        } else if v < median0 {
            neg += 1;
        }
    }
    let n = pos + neg;
    if n == 0 {
        return Err(SoError::InvalidInput(
            "sign_test: all observations equal median0".to_owned(),
        ));
    }
    let mut res = binomial_test(pos, n, 0.5, alt)?;
    res.test_name = "Exact sign test".to_owned();
    res.statistic = pos as f64;
    res.null_value = Some(median0);
    Ok(res)
}

/// Wald–Wolfowitz runs test of randomness above and below the sample median.
///
/// Observations exactly equal to the sample median are excluded before counting runs.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if fewer than 2 non-median observations exist
/// or if all non-median observations fall on one side of the median, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn runs_test(x: &[f64]) -> SoResult<HypothesisTest> {
    let sorted = sorted_finite("x", x)?;
    let med = quantile_sorted_unchecked(&sorted, 0.5, QuantileMethod::R7);
    let signs: Vec<bool> = x.iter().filter(|&&v| v != med).map(|&v| v > med).collect();
    let n1 = signs.iter().filter(|&&b| b).count();
    let n2 = signs.len() - n1;
    if n1 == 0 || n2 == 0 {
        return Err(SoError::InsufficientObservations {
            context: "runs_test observations on both sides of median".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let mut runs = 1usize;
    for w in signs.windows(2) {
        if w[0] != w[1] {
            runs += 1;
        }
    }

    let nf1 = n1 as f64;
    let nf2 = n2 as f64;
    let n = nf1 + nf2;
    let two_n1_n2 = 2.0 * nf1 * nf2;
    let mu = 1.0 + two_n1_n2 / n;
    let var = (two_n1_n2 * (two_n1_n2 - n)) / (n * n * (n - 1.0));
    let (z, p_value) = if var <= 0.0 {
        (0.0, 1.0)
    } else {
        let z = ((runs as f64) - mu) / var.sqrt();
        let p = (2.0 * Normal::standard().sf(z.abs())).clamp(0.0, 1.0);
        (z, p)
    };

    Ok(HypothesisTest {
        test_name: "Wald-Wolfowitz runs test".to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: Alternative::TwoSided,
        estimate: Some(runs as f64),
        null_value: Some(mu),
        conf_int: None,
    })
}

/// Pearson's $\chi^2$ goodness-of-fit test (matching `scipy.stats.chisquare`).
///
/// When `expected` is `None`, tests against equal uniform expected frequencies.
/// Degrees of freedom equal `observed.len() - 1 - ddof`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] for negative counts, non-positive expected counts,
/// mismatched expected/observed totals, or non-positive degrees of freedom;
/// [`SoError::DimensionMismatch`] if `observed` and `expected` lengths disagree;
/// or [`SoError::NonFiniteInput`] on non-finite entries.
pub fn chi2_gof(
    observed: &[f64],
    expected: Option<&[f64]>,
    ddof: usize,
) -> SoResult<HypothesisTest> {
    validate_non_empty("observed", observed)?;
    validate_finite_slice("observed", observed)?;
    let k = observed.len();
    if k <= ddof + 1 {
        return Err(SoError::InvalidInput(format!(
            "chi2_gof requires observed.len() ({k}) > ddof + 1 ({})",
            ddof + 1
        )));
    }
    let mut obs_sum = NeumaierSum::new();
    for (idx, &o) in observed.iter().enumerate() {
        if o < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "chi2_gof: observed count at index {idx} must be non-negative, got {o}"
            )));
        }
        obs_sum.add(o);
    }
    let total = obs_sum.sum();
    if total <= 0.0 {
        return Err(SoError::InvalidInput(
            "chi2_gof: total observed count must be strictly positive".to_owned(),
        ));
    }

    let exp_vec: Vec<f64> = match expected {
        Some(exp) => {
            if exp.len() != k {
                return Err(SoError::DimensionMismatch {
                    context: "chi2_gof expected".to_owned(),
                    expected: k,
                    actual: exp.len(),
                });
            }
            validate_finite_slice("expected", exp)?;
            let mut exp_sum = NeumaierSum::new();
            for (idx, &e) in exp.iter().enumerate() {
                if e <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "chi2_gof: expected count at index {idx} must be strictly positive, got {e}"
                    )));
                }
                exp_sum.add(e);
            }
            let e_tot = exp_sum.sum();
            if (e_tot - total).abs() > 1e-6 * total.max(1.0) {
                return Err(SoError::InvalidInput(format!(
                    "chi2_gof: sum of expected ({e_tot}) must match sum of observed ({total})"
                )));
            }
            exp.to_vec()
        }
        None => vec![total / (k as f64); k],
    };

    let mut chi2 = NeumaierSum::new();
    for (&o, &e) in observed.iter().zip(exp_vec.iter()) {
        let d = o - e;
        chi2.add((d * d) / e);
    }
    let stat = chi2.sum().max(0.0);
    let df = (k - 1 - ddof) as f64;
    let p_value = ChiSquared::new(df)?.sf(stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Chi-squared goodness-of-fit test".to_owned(),
        statistic: stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Two-way contingency-table test of independence computing Pearson's $\chi^2$
/// (with optional Yates continuity correction for $2 \times 2$ tables), the log-likelihood
/// ratio $G$-test, expected frequencies, and Cramér's $V$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `table` is smaller than $2 \times 2$, contains
/// negative entries, or has any zero row or column total; or [`SoError::NonFiniteInput`]
/// on non-finite entries.
pub fn chi2_contingency(table: MatRef<'_, f64>, correction: bool) -> SoResult<ContingencyResult> {
    let r = table.nrows();
    let c = table.ncols();
    if r < 2 || c < 2 {
        return Err(SoError::InvalidInput(format!(
            "chi2_contingency requires at least a 2x2 table, got {r}x{c}"
        )));
    }
    validate_finite_mat("table", table)?;

    let mut row_sums = vec![0.0_f64; r];
    let mut col_sums = vec![0.0_f64; c];
    let mut total = 0.0_f64;
    for i in 0..r {
        for j in 0..c {
            let v = table[(i, j)];
            if v < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "chi2_contingency: negative cell count {v} at ({i}, {j})"
                )));
            }
            row_sums[i] += v;
            col_sums[j] += v;
            total += v;
        }
    }
    if total <= 0.0 {
        return Err(SoError::InvalidInput(
            "chi2_contingency: table total must be strictly positive".to_owned(),
        ));
    }
    for (i, &rs) in row_sums.iter().enumerate() {
        if rs <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "chi2_contingency: row {i} has zero sum"
            )));
        }
    }
    for (j, &cs) in col_sums.iter().enumerate() {
        if cs <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "chi2_contingency: column {j} has zero sum"
            )));
        }
    }

    let apply_yates = correction && r == 2 && c == 2;
    let mut expected = Vec::with_capacity(r * c);
    let mut chi2_sum = NeumaierSum::new();
    let mut g_sum = NeumaierSum::new();

    for i in 0..r {
        for j in 0..c {
            let o = table[(i, j)];
            let e = row_sums[i] * col_sums[j] / total;
            expected.push(e);

            let diff = if apply_yates {
                let d = e - o;
                let shift = 0.5_f64.min(d.abs());
                o + shift.copysign(d) - e
            } else {
                o - e
            };
            chi2_sum.add((diff * diff) / e);

            let o_adj = if apply_yates {
                let d = e - o;
                let shift = 0.5_f64.min(d.abs());
                o + shift.copysign(d)
            } else {
                o
            };
            if o_adj > 0.0 {
                g_sum.add(o_adj * (o_adj / e).ln());
            }
        }
    }

    let chi2_stat = chi2_sum.sum().max(0.0);
    let g_stat = (2.0 * g_sum.sum()).max(0.0);
    let df = ((r - 1) * (c - 1)) as f64;
    let dist = ChiSquared::new(df)?;

    let min_dim = (r - 1).min(c - 1) as f64;
    let cramers_v = (chi2_stat / (total * min_dim)).sqrt().clamp(0.0, 1.0);

    Ok(ContingencyResult {
        pearson: HypothesisTest {
            test_name: if apply_yates {
                "Pearson chi-squared contingency test (Yates)".to_owned()
            } else {
                "Pearson chi-squared contingency test".to_owned()
            },
            statistic: chi2_stat,
            p_value: dist.sf(chi2_stat).clamp(0.0, 1.0),
            df: Some(df),
            alternative: Alternative::Greater,
            estimate: Some(cramers_v),
            null_value: None,
            conf_int: None,
        },
        g_test: HypothesisTest {
            test_name: "Log-likelihood ratio G-test".to_owned(),
            statistic: g_stat,
            p_value: dist.sf(g_stat).clamp(0.0, 1.0),
            df: Some(df),
            alternative: Alternative::Greater,
            estimate: Some(cramers_v),
            null_value: None,
            conf_int: None,
        },
        expected,
        nrows: r,
        ncols: c,
        cramers_v,
    })
}

/// Fisher's exact test for a $2 \times 2$ contingency table `[[a, b], [c, d]]`
/// using the exact [`Hypergeometric`] distribution (matching `scipy.stats.fisher_exact`).
///
/// `statistic` and `estimate` report the sample odds ratio $(a d) / (b c)$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if the table total is zero or exceeds `i64::MAX`.
pub fn fisher_exact_2x2(table: [[u64; 2]; 2], alt: Alternative) -> SoResult<HypothesisTest> {
    let a = table[0][0];
    let b = table[0][1];
    let c = table[1][0];
    let d = table[1][1];
    let r0 = a
        .checked_add(b)
        .ok_or_else(|| SoError::InvalidInput("fisher_exact_2x2: row 0 sum overflow".to_owned()))?;
    let r1 = c
        .checked_add(d)
        .ok_or_else(|| SoError::InvalidInput("fisher_exact_2x2: row 1 sum overflow".to_owned()))?;
    let c0 = a
        .checked_add(c)
        .ok_or_else(|| SoError::InvalidInput("fisher_exact_2x2: col 0 sum overflow".to_owned()))?;
    let n = r0.checked_add(r1).ok_or_else(|| {
        SoError::InvalidInput("fisher_exact_2x2: table total overflow".to_owned())
    })?;
    if n == 0 {
        return Err(SoError::InvalidInput(
            "fisher_exact_2x2: table total must be strictly positive".to_owned(),
        ));
    }

    let odds_ratio = if b == 0 || c == 0 {
        if a == 0 || d == 0 { 1.0 } else { f64::INFINITY }
    } else {
        ((a as f64) * (d as f64)) / ((b as f64) * (c as f64))
    };

    let hg = Hypergeometric::new(n, c0, r0)?;
    let p_value = match alt {
        Alternative::Less => hg.cdf(a as i64).clamp(0.0, 1.0),
        Alternative::Greater => {
            if a == 0 {
                1.0
            } else {
                hg.sf((a - 1) as i64).clamp(0.0, 1.0)
            }
        }
        Alternative::TwoSided => {
            let (lo, hi_opt) = hg.support();
            let hi = hi_opt.unwrap_or(r0.min(c0) as i64);
            let lp_obs = hg.log_pmf(a as i64);
            let thresh = lp_obs + 1e-12;
            let mut logs = Vec::new();
            for k in lo..=hi {
                let lp = hg.log_pmf(k);
                if lp <= thresh {
                    logs.push(lp);
                }
            }
            if logs.is_empty() {
                0.0
            } else {
                logsumexp(&logs).exp().clamp(0.0, 1.0)
            }
        }
    };

    Ok(HypothesisTest {
        test_name: "Fisher's exact 2x2 test".to_owned(),
        statistic: odds_ratio,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(odds_ratio),
        null_value: Some(1.0),
        conf_int: None,
    })
}

/// McNemar's test for paired nominal $2 \times 2$ data `[[a, b], [c, d]]`
/// (exact Binomial($b + c, 0.5$) when `exact = true`, or $\chi^2_1$ with optional
/// Edwards continuity correction when `exact = false`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `b + c` overflows `u64` or exceeds `i64::MAX`.
pub fn mcnemar_test(
    table: [[u64; 2]; 2],
    exact: bool,
    continuity: bool,
) -> SoResult<HypothesisTest> {
    let b = table[0][1];
    let c = table[1][0];
    let n = b
        .checked_add(c)
        .ok_or_else(|| SoError::InvalidInput("mcnemar_test: discordant sum overflow".to_owned()))?;
    if n == 0 {
        return Ok(HypothesisTest {
            test_name: "McNemar test".to_owned(),
            statistic: 0.0,
            p_value: 1.0,
            df: if exact { None } else { Some(1.0) },
            alternative: Alternative::TwoSided,
            estimate: Some(0.0),
            null_value: Some(0.0),
            conf_int: None,
        });
    }

    if exact {
        let k = b.min(c);
        let bin = Binomial::new(n, 0.5)?;
        let p_value = (2.0 * bin.cdf(k as i64)).clamp(0.0, 1.0);
        Ok(HypothesisTest {
            test_name: "McNemar exact test".to_owned(),
            statistic: k as f64,
            p_value,
            df: None,
            alternative: Alternative::TwoSided,
            estimate: Some((b as f64) / (n as f64)),
            null_value: Some(0.5),
            conf_int: None,
        })
    } else {
        let diff = (b as f64 - c as f64).abs();
        let num = if continuity {
            (diff - 1.0).max(0.0)
        } else {
            diff
        };
        let chi2 = (num * num) / (n as f64);
        let p_value = ChiSquared::new(1.0)?.sf(chi2).clamp(0.0, 1.0);
        Ok(HypothesisTest {
            test_name: if continuity {
                "McNemar chi-squared test (continuity corrected)".to_owned()
            } else {
                "McNemar chi-squared test".to_owned()
            },
            statistic: chi2,
            p_value,
            df: Some(1.0),
            alternative: Alternative::TwoSided,
            estimate: Some((b as f64) / (n as f64)),
            null_value: Some(0.5),
            conf_int: None,
        })
    }
}

/// Cochran's $Q$ test for $k \ge 2$ matched binary treatments across $n$ blocks
/// (each entry of `binary_matrix` must be `0.0` or `1.0`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows == 0` or `ncols < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if any
/// entry is neither `0.0` nor `1.0`.
pub fn cochran_q(binary_matrix: MatRef<'_, f64>) -> SoResult<HypothesisTest> {
    let n = binary_matrix.nrows();
    let k = binary_matrix.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "cochran_q blocks".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cochran_q treatments".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("binary_matrix", binary_matrix)?;

    let mut col_sums = vec![0.0_f64; k];
    let mut sum_l2 = 0.0_f64;
    let mut total = 0.0_f64;
    for i in 0..n {
        let mut row_sum = 0.0_f64;
        for (j, csum) in col_sums.iter_mut().enumerate() {
            let v = binary_matrix[(i, j)];
            if v != 0.0 && v != 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "cochran_q: entries must be 0.0 or 1.0, got {v} at ({i}, {j})"
                )));
            }
            row_sum += v;
            *csum += v;
        }
        sum_l2 += row_sum * row_sum;
        total += row_sum;
    }

    let kf = k as f64;
    let sum_t2: f64 = col_sums.iter().map(|&t| t * t).sum();
    let denom = kf * total - sum_l2;
    let df = kf - 1.0;
    let (q_stat, p_value) = if denom <= 0.0 {
        (0.0, 1.0)
    } else {
        let q = ((kf - 1.0) * (kf * sum_t2 - total * total) / denom).max(0.0);
        let p = ChiSquared::new(df)?.sf(q).clamp(0.0, 1.0);
        (q, p)
    };

    Ok(HypothesisTest {
        test_name: "Cochran's Q test".to_owned(),
        statistic: q_stat,
        p_value,
        df: Some(df),
        alternative: Alternative::Greater,
        estimate: None,
        null_value: None,
        conf_int: None,
    })
}

/// Exact two-sided or one-sided Binomial test of $H_0: p = p_0$ in $O(\log n)$ time
/// with exact Clopper–Pearson 95% confidence interval (matching `scipy.stats.binomtest`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n == 0`, `k > n`, or `p0` is outside `[0, 1]`,
/// or [`SoError::NonFiniteInput`] if `p0` is non-finite.
pub fn binomial_test(k: u64, n: u64, p0: f64, alt: Alternative) -> SoResult<HypothesisTest> {
    if n == 0 {
        return Err(SoError::InvalidInput(
            "binomial_test requires n >= 1".to_owned(),
        ));
    }
    if k > n {
        return Err(SoError::InvalidInput(format!(
            "binomial_test requires k ({k}) <= n ({n})"
        )));
    }
    validate_probability("p0", p0)?;

    let bin = Binomial::new(n, p0)?;
    let p_value = match alt {
        Alternative::Less => bin.cdf(k as i64).clamp(0.0, 1.0),
        Alternative::Greater => {
            if k == 0 {
                1.0
            } else {
                bin.sf((k - 1) as i64).clamp(0.0, 1.0)
            }
        }
        Alternative::TwoSided => {
            if p0 == 0.0 {
                if k == 0 { 1.0 } else { 0.0 }
            } else if p0 == 1.0 {
                if k == n { 1.0 } else { 0.0 }
            } else if (p0 - 0.5).abs() == 0.0 {
                (2.0 * bin.cdf(k.min(n - k) as i64)).clamp(0.0, 1.0)
            } else {
                let mode = (((n + 1) as f64) * p0).floor().clamp(0.0, n as f64) as u64;
                let lp_k = bin.log_pmf(k as i64);
                let thresh = lp_k + 1e-12;
                if k == mode || bin.log_pmf(mode as i64) <= thresh {
                    1.0
                } else if k < mode {
                    let p_left = bin.cdf(k as i64);
                    let p_right = if bin.log_pmf(n as i64) > thresh {
                        0.0
                    } else {
                        let mut lo = mode.max(k + 1);
                        let mut hi = n;
                        while lo < hi {
                            let mid = lo + (hi - lo) / 2;
                            if bin.log_pmf(mid as i64) <= thresh {
                                hi = mid;
                            } else {
                                lo = mid + 1;
                            }
                        }
                        bin.sf((hi - 1) as i64)
                    };
                    (p_left + p_right).clamp(0.0, 1.0)
                } else {
                    let p_right = bin.sf((k - 1) as i64);
                    let p_left = if bin.log_pmf(0) > thresh {
                        0.0
                    } else {
                        let mut lo = 0u64;
                        let mut hi = mode.min(k - 1);
                        while lo < hi {
                            let mid = lo + (hi - lo).div_ceil(2);
                            if bin.log_pmf(mid as i64) <= thresh {
                                lo = mid;
                            } else {
                                hi = mid - 1;
                            }
                        }
                        bin.cdf(lo as i64)
                    };
                    (p_left + p_right).clamp(0.0, 1.0)
                }
            }
        }
    };

    let phat = (k as f64) / (n as f64);
    let conf_int = if alt == Alternative::TwoSided {
        let lo = if k == 0 {
            0.0
        } else {
            betaincinv(k as f64, (n - k + 1) as f64, 0.025)
        };
        let hi = if k == n {
            1.0
        } else {
            betaincinv((k + 1) as f64, (n - k) as f64, 0.975)
        };
        Some(ConfInt::new(lo, hi, 0.95)?)
    } else {
        None
    };

    Ok(HypothesisTest {
        test_name: "Exact binomial test".to_owned(),
        statistic: phat,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(phat),
        null_value: Some(p0),
        conf_int,
    })
}

#[cfg(test)]
mod tests {
    use so_linalg::mat_from_row_major;

    use super::*;

    #[test]
    fn mann_whitney_and_wilcoxon_exact_dp_match_analytical_values() {
        // Complete separation n1=3, n2=3 => U1=0, P(U <= 0) = 1/C(6,3) = 1/20, two-sided = 0.1
        let mwu = mann_whitney_u(
            &[1.0, 2.0, 3.0],
            &[10.0, 11.0, 12.0],
            Alternative::TwoSided,
            true,
        )
        .unwrap();
        assert_eq!(mwu.statistic, 0.0);
        assert!((mwu.p_value - 0.1).abs() < 1e-14);

        // Tied sample triggers asymptotic normal path
        let mwu_tie = mann_whitney_u(
            &[1.0, 2.0, 2.0, 3.0, 4.0],
            &[2.0, 5.0, 6.0, 7.0, 8.0],
            Alternative::Less,
            true,
        )
        .unwrap();
        assert!(mwu_tie.p_value < 0.05);

        // Exact Wilcoxon signed-rank n=5 all positive => W+=15, P = 1/32, two-sided = 2/32 = 0.0625
        let wil = wilcoxon_signed_rank(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            None,
            Alternative::TwoSided,
            WilcoxonZeroMethod::Wilcox,
            true,
        )
        .unwrap();
        assert_eq!(wil.statistic, 0.0);
        assert!((wil.p_value - 0.0625).abs() < 1e-14);

        // Pratt zero-method with zeros
        let pratt = wilcoxon_signed_rank(
            &[0.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            None,
            Alternative::Greater,
            WilcoxonZeroMethod::Pratt,
            true,
        )
        .unwrap();
        assert!(pratt.p_value < 0.02);
    }

    #[test]
    fn kruskal_friedman_brunner_munzel_mood_sign_and_runs() {
        let g1 = [1.0, 2.0, 3.0, 4.0, 5.0];
        let g2 = [2.0, 3.0, 4.0, 5.0, 6.0];
        let g3 = [20.0, 21.0, 22.0, 23.0, 24.0];
        let kw = kruskal_wallis(&[&g1, &g2, &g3]).unwrap();
        assert!(kw.p_value < 0.01);

        let mood = mood_median_test(&[&g1, &g2, &g3]).unwrap();
        assert!(mood.p_value < 0.05);

        // Friedman: 5 blocks x 3 treatments consistently ordered
        let blocks = mat_from_row_major(
            &[
                1.0, 2.0, 3.0, //
                1.5, 2.5, 3.5, //
                0.8, 1.9, 4.1, //
                2.0, 3.0, 5.0, //
                1.1, 2.2, 3.3,
            ],
            5,
            3,
        )
        .unwrap();
        let fr = friedman_test(blocks.as_ref()).unwrap();
        assert!((fr.statistic - 10.0).abs() < 1e-13);
        assert!(fr.p_value < 0.01);

        // Brunner-Munzel overlapping & completely separated samples
        let bm = brunner_munzel(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[3.0, 4.0, 5.0, 6.0, 7.0],
            Alternative::Less,
        )
        .unwrap();
        assert!(bm.estimate.unwrap() > 0.7);
        assert!(bm.p_value < 0.05);
        let bm_sep =
            brunner_munzel(&[1.0, 2.0, 3.0], &[10.0, 11.0, 12.0], Alternative::Less).unwrap();
        assert_eq!(bm_sep.p_value, 0.0);

        // Sign & runs tests
        let st = sign_test(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            0.0,
            Alternative::Greater,
        )
        .unwrap();
        assert!((st.p_value - 1.0 / 256.0).abs() < 1e-14);

        let rt = runs_test(&[1.0, 1.0, 1.0, 1.0, 1.0, 9.0, 9.0, 9.0, 9.0, 9.0]).unwrap();
        assert!(rt.p_value < 0.02);
    }

    #[test]
    fn contingency_fisher_mcnemar_cochran_and_binomial_match_exact() {
        let gof = chi2_gof(&[16.0, 18.0, 16.0, 14.0, 12.0, 12.0], None, 0).unwrap();
        assert!(gof.p_value > 0.5);

        let tbl = mat_from_row_major(&[30.0, 10.0, 5.0, 35.0], 2, 2).unwrap();
        let cont = chi2_contingency(tbl.as_ref(), true).unwrap();
        assert!(cont.pearson.p_value < 1e-6);
        assert!(cont.g_test.p_value < 1e-6);
        assert!(cont.cramers_v > 0.5);

        // Fisher's exact classic Lady Tasting Tea [[4, 0], [0, 4]]: two-sided p = 2 / C(8,4) = 2/70
        let tea = fisher_exact_2x2([[4, 0], [0, 4]], Alternative::TwoSided).unwrap();
        assert!((tea.p_value - 2.0 / 70.0).abs() < 1e-14);
        let tea_g = fisher_exact_2x2([[4, 0], [0, 4]], Alternative::Greater).unwrap();
        assert!((tea_g.p_value - 1.0 / 70.0).abs() < 1e-14);

        // McNemar exact: b=10, c=1 => 2 * P(Bin(11, 0.5) <= 1) = 2 * 12 / 2048 = 24/2048
        let mc = mcnemar_test([[20, 10], [1, 15]], true, false).unwrap();
        assert!((mc.p_value - 24.0 / 2048.0).abs() < 1e-14);

        // Cochran's Q
        let bin_mat = mat_from_row_major(
            &[
                1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                1.0, 1.0, 0.0, //
                1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0, //
                1.0, 0.0, 0.0,
            ],
            6,
            3,
        )
        .unwrap();
        let cq = cochran_q(bin_mat.as_ref()).unwrap();
        assert!(cq.p_value < 0.01);

        // Exact Binomial two-sided asymmetric p0=0.25, k=7, n=10
        let bt = binomial_test(7, 10, 0.25, Alternative::TwoSided).unwrap();
        let bin = Binomial::new(10, 0.25).unwrap();
        let lp7 = bin.log_pmf(7);
        let brute: f64 = (0..=10)
            .filter(|&j| bin.log_pmf(j) <= lp7 + 1e-12)
            .map(|j| bin.pmf(j))
            .sum();
        assert!((bt.p_value - brute).abs() < 1e-13);
        assert!(bt.conf_int.unwrap().contains(0.7));
    }
}
