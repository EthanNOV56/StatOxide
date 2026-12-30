//! Applied statistics expansion for `so-stats` (zero overlap with existing `so-stats`
//! functions):
//!
//! - Exact unconditional $2 \times 2$ tests: [`barnard_exact_2x2`], [`boschloo_exact_2x2`].
//! - Ordered-alternative & trend rank tests: [`jonckheere_terpstra_test`], [`page_trend_test`].
//! - Missing TOST equivalence tests: [`tost_1samp`], [`tost_paired`],
//!   [`tost_two_proportions`], [`tost_correlation`].
//! - Exact noncentral power & sample-size calculators: [`power_one_sample_mean`],
//!   [`power_paired_mean`], [`power_anova_oneway`], [`power_chi2_gof`], [`power_correlation`]
//!   and their matching `sample_size_*` inverses.
//! - Inter-rater & psychometric reliability: [`icc`] (`ICC(1,1)`..`ICC(3,k)`),
//!   [`cronbach_alpha`] (Feldt CI), [`krippendorff_alpha`] (all 4 scales).
//! - Repeated-measures one-way ANOVA with Mauchly sphericity and Greenhouse–Geisser /
//!   Huynh–Feldt corrections: [`rm_anova`].
//! - Oaxaca–Blinder 2-fold & 3-fold decomposition with Jann (2008) analytical SEs:
//!   [`oaxaca_blinder`].
//! - Circular / directional statistics: [`circular_mean`], [`circular_resultant_length`],
//!   [`rayleigh_test`], [`watson_williams_test`].

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, validate_finite_slice,
    validate_positive,
};
use so_dist::{ChiSquared, ContinuousDist, FisherF, Normal, StudentT};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec, dot, gram_xtwx,
    mat_mul, mat_mul_t, mat_vec_mul, symmetrize, trace, validate_finite_mat,
};
use so_optim::{brent_min, brent_root_try};
use so_special::{
    NeumaierSum, bessel_i0e, bessel_i1e, ln_binomial, logsumexp, ncf_sf, nchisq_sf, nct_cdf,
    norm_cdf, norm_isf, norm_ppf, norm_sf,
};

use crate::descriptive::{
    mean_and_sse, rank_average_and_tie_sum, symmetric_p_value, validate_alpha,
    validate_finite_scalar, validate_min_len_finite, validate_non_empty_finite,
    validate_same_len_finite,
};
use crate::extended_tests::TostResult;
use crate::nonparametric::fisher_exact_2x2;

// ============================================================================
// 1. Exact Unconditional 2x2 Tests (Barnard & Boschloo)
// ============================================================================

/// Test statistic choice for [`barnard_exact_2x2`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BarnardStatistic {
    /// Pooled-variance score statistic (Z-pooled; default).
    #[default]
    Score,
    /// Unpooled Wald statistic (Z-unpooled).
    Wald,
}

/// Result returned by [`barnard_exact_2x2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarnardResult {
    /// Observed Barnard test statistic (pooled score or unpooled Wald).
    pub statistic: f64,
    /// Maximized exact unconditional $p$-value over $\pi \in \[0, 1\]$.
    pub p_value: f64,
    /// Nuisance probability $\hat{\pi} \in \[0, 1\]$ maximizing the tail probability.
    pub nuisance_param: f64,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
    /// Test statistic variant used.
    pub statistic_kind: BarnardStatistic,
}

/// Result returned by [`boschloo_exact_2x2`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoschlooResult {
    /// Observed Fisher's exact $p$-value used as the ordering statistic.
    pub fisher_p_value: f64,
    /// Maximized exact unconditional Boschloo $p$-value over $\pi \in \[0, 1\]$.
    pub p_value: f64,
    /// Nuisance probability $\hat{\pi} \in \[0, 1\]$ maximizing the tail probability.
    pub nuisance_param: f64,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
}

const MAX_UNCONDITIONAL_2X2_N: usize = 2000;

fn parse_2x2_columns(
    ctx: &str,
    table: [[u64; 2]; 2],
) -> SoResult<(usize, usize, usize, usize, usize)> {
    let a = usize::try_from(table[0][0])
        .map_err(|_| SoError::InvalidInput(format!("{ctx}: table count overflow")))?;
    let b = usize::try_from(table[0][1])
        .map_err(|_| SoError::InvalidInput(format!("{ctx}: table count overflow")))?;
    let c = usize::try_from(table[1][0])
        .map_err(|_| SoError::InvalidInput(format!("{ctx}: table count overflow")))?;
    let d = usize::try_from(table[1][1])
        .map_err(|_| SoError::InvalidInput(format!("{ctx}: table count overflow")))?;
    let n1 = a
        .checked_add(c)
        .ok_or_else(|| SoError::InvalidInput(format!("{ctx}: column 0 sum overflow")))?;
    let n2 = b
        .checked_add(d)
        .ok_or_else(|| SoError::InvalidInput(format!("{ctx}: column 1 sum overflow")))?;
    let n_tot = n1
        .checked_add(n2)
        .ok_or_else(|| SoError::InvalidInput(format!("{ctx}: table total overflow")))?;
    if n1 == 0 || n2 == 0 {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: both column totals must be >= 1, got n1={n1}, n2={n2}"
        )));
    }
    if n_tot > MAX_UNCONDITIONAL_2X2_N {
        return Err(SoError::InvalidInput(format!(
            "{ctx}: table total N={n_tot} exceeds exact unconditional limit {MAX_UNCONDITIONAL_2X2_N}"
        )));
    }
    Ok((a, b, n1, n2, n_tot))
}

#[inline]
fn barnard_stat_val(x1: usize, x2: usize, n1: usize, n2: usize, kind: BarnardStatistic) -> f64 {
    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let p1 = (x1 as f64) / n1f;
    let p2 = (x2 as f64) / n2f;
    let diff = p1 - p2;
    if diff == 0.0 {
        return 0.0;
    }
    let var = match kind {
        BarnardStatistic::Score => {
            let p_pool = ((x1 + x2) as f64) / (n1f + n2f);
            p_pool * (1.0 - p_pool) * (1.0 / n1f + 1.0 / n2f)
        }
        BarnardStatistic::Wald => p1 * (1.0 - p1) / n1f + p2 * (1.0 - p2) / n2f,
    };
    if var <= 0.0 { 0.0 } else { diff / var.sqrt() }
}

/// Maximize $P(\mathcal{C} \mid \pi) = \sum_{s=0}^N W_s \pi^s (1 - \pi)^{N - s}$ over
/// $\pi \in \[0, 1\]$ using $O(N)$ log-space evaluation, a 256-point grid, and `brent_min` polishing.
fn maximize_nuisance_prob(log_ws: &[Option<f64>], n_tot: usize) -> (f64, f64) {
    let active: Vec<(usize, f64)> = log_ws
        .iter()
        .enumerate()
        .filter_map(|(s, &lw)| lw.map(|v| (s, v)))
        .collect();
    if active.is_empty() {
        return (0.0, 0.5);
    }

    let eval_prob = |pi: f64| -> f64 {
        if pi <= 0.0 {
            return if log_ws[0].is_some() { 1.0 } else { 0.0 };
        }
        if pi >= 1.0 {
            return if log_ws[n_tot].is_some() { 1.0 } else { 0.0 };
        }
        let lp = pi.ln();
        let lq = (-pi).ln_1p();
        let mut terms = Vec::with_capacity(active.len());
        for &(s, lw) in &active {
            terms.push(lw + (s as f64) * lp + ((n_tot - s) as f64) * lq);
        }
        logsumexp(&terms).exp().clamp(0.0, 1.0)
    };

    const GRID: usize = 256;
    let mut grid_pi = [0.0_f64; GRID + 1];
    let mut grid_p = [0.0_f64; GRID + 1];
    let mut best_idx = 0usize;
    let mut best_p = -1.0_f64;
    for i in 0..=GRID {
        let pi = (i as f64) / (GRID as f64);
        let p = eval_prob(pi);
        grid_pi[i] = pi;
        grid_p[i] = p;
        if p > best_p {
            best_p = p;
            best_idx = i;
        }
    }

    let mut best_pi = grid_pi[best_idx];

    // Polish top local maxima (plus neighborhood of global grid maximum) via `brent_min`.
    let mut candidates = vec![best_idx];
    for i in 1..GRID {
        if grid_p[i] >= grid_p[i - 1] && grid_p[i] >= grid_p[i + 1] && i != best_idx {
            candidates.push(i);
        }
    }
    candidates.sort_by(|&a, &b| grid_p[b].total_cmp(&grid_p[a]));
    candidates.truncate(4);

    for idx in candidates {
        let lo = if idx == 0 { 0.0 } else { grid_pi[idx - 1] };
        let hi = if idx == GRID { 1.0 } else { grid_pi[idx + 1] };
        if hi > lo
            && let Ok((pi_opt, neg_p)) = brent_min(|pi| -eval_prob(pi), lo, hi, 1e-10, 100)
        {
            let p_opt = (-neg_p).clamp(0.0, 1.0);
            if p_opt > best_p {
                best_p = p_opt;
                best_pi = pi_opt;
            }
        }
    }

    (best_p.clamp(0.0, 1.0), best_pi.clamp(0.0, 1.0))
}

fn aggregate_critical_log_weights<F>(n1: usize, n2: usize, in_region: F) -> Vec<Option<f64>>
where
    F: Fn(usize, usize) -> bool,
{
    let n_tot = n1 + n2;
    let lbinom1: Vec<f64> = (0..=n1).map(|k| ln_binomial(n1 as u64, k as u64)).collect();
    let lbinom2: Vec<f64> = (0..=n2).map(|k| ln_binomial(n2 as u64, k as u64)).collect();
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_tot + 1];

    for x1 in 0..=n1 {
        for x2 in 0..=n2 {
            if in_region(x1, x2) {
                buckets[x1 + x2].push(lbinom1[x1] + lbinom2[x2]);
            }
        }
    }

    buckets
        .into_iter()
        .map(|v| {
            if v.is_empty() {
                None
            } else {
                Some(logsumexp(&v))
            }
        })
        .collect()
}

/// Barnard's (1945) exact unconditional $2 \times 2$ test on `[[a, b], [c, d]]` with fixed
/// column totals $n_1 = a + c$ and $n_2 = b + d$.
///
/// Pre-aggregates critical-region binomial log-weights by row sum $s = x_1 + x_2$ for $O(N)$
/// nuisance-parameter evaluation and maximizes over $\pi \in \[0, 1\]$ via a 256-point grid
/// plus Brent polishing.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if either column total is zero or $N > 2000$.
pub fn barnard_exact_2x2(
    table: [[u64; 2]; 2],
    alt: Alternative,
    statistic: BarnardStatistic,
) -> SoResult<BarnardResult> {
    let (a, b, n1, n2, n_tot) = parse_2x2_columns("barnard_exact_2x2", table)?;
    let t_obs = barnard_stat_val(a, b, n1, n2, statistic);
    let abs_obs = t_obs.abs();
    let tol = 1e-12;

    let log_ws = aggregate_critical_log_weights(n1, n2, |x1, x2| {
        let t = barnard_stat_val(x1, x2, n1, n2, statistic);
        match alt {
            Alternative::Greater => t >= t_obs - tol,
            Alternative::Less => t <= t_obs + tol,
            Alternative::TwoSided => t.abs() >= abs_obs - tol,
        }
    });

    let (p_value, nuisance_param) = maximize_nuisance_prob(&log_ws, n_tot);
    Ok(BarnardResult {
        statistic: t_obs,
        p_value,
        nuisance_param,
        alternative: alt,
        statistic_kind: statistic,
    })
}

/// Boschloo's (1970) exact unconditional $2 \times 2$ test using Fisher's exact $p$-value
/// as the ordering statistic on `[[a, b], [c, d]]` with fixed column totals.
///
/// Uniformly more powerful than [`fisher_exact_2x2`] at every fixed significance level.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if either column total is zero or $N > 2000$.
pub fn boschloo_exact_2x2(table: [[u64; 2]; 2], alt: Alternative) -> SoResult<BoschlooResult> {
    let (_, _, n1, n2, n_tot) = parse_2x2_columns("boschloo_exact_2x2", table)?;
    let fisher_p = fisher_exact_2x2(table, alt)?.p_value;
    let thresh = fisher_p + 1e-12;

    let lbinom1: Vec<f64> = (0..=n1).map(|k| ln_binomial(n1 as u64, k as u64)).collect();
    let lbinom2: Vec<f64> = (0..=n2).map(|k| ln_binomial(n2 as u64, k as u64)).collect();
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_tot + 1];

    for x1 in 0..=n1 {
        for x2 in 0..=n2 {
            let sub = [[x1 as u64, x2 as u64], [(n1 - x1) as u64, (n2 - x2) as u64]];
            let p_xy = fisher_exact_2x2(sub, alt)?.p_value;
            if p_xy <= thresh {
                buckets[x1 + x2].push(lbinom1[x1] + lbinom2[x2]);
            }
        }
    }

    let log_ws: Vec<Option<f64>> = buckets
        .into_iter()
        .map(|v| {
            if v.is_empty() {
                None
            } else {
                Some(logsumexp(&v))
            }
        })
        .collect();
    let (p_value, nuisance_param) = maximize_nuisance_prob(&log_ws, n_tot);

    Ok(BoschlooResult {
        fisher_p_value: fisher_p,
        p_value,
        nuisance_param,
        alternative: alt,
    })
}

// ============================================================================
// 2. Ordered & Trend Nonparametric Tests (Jonckheere–Terpstra & Page)
// ============================================================================

/// Exact untied Jonckheere–Terpstra null PMF via convolution of independent Mann–Whitney
/// Gaussian $q$-binomial generating polynomials.
fn jt_exact_pmf(sizes: &[usize]) -> Vec<f64> {
    let mut pmf = vec![1.0_f64];
    let mut prev_sum = sizes[0];
    for &ng in &sizes[1..] {
        // Compute q-binomial [prev_sum + ng choose ng]_q via exact DP.
        let max_u = prev_sum * ng;
        let mut dp = vec![vec![0.0_f64; max_u + 1]; ng + 1];
        dp[0][0] = 1.0;
        for step in 1..=(prev_sum + ng) {
            let k_hi = step.min(ng);
            for k in (1..=k_hi).rev() {
                let shift = step - k;
                for u in shift..=max_u {
                    dp[k][u] += dp[k - 1][u - shift];
                }
            }
        }
        let u_pmf = &dp[ng];
        let u_tot: f64 = u_pmf.iter().sum();
        let mut next = vec![0.0_f64; pmf.len() + max_u];
        for (i, &p1) in pmf.iter().enumerate() {
            if p1 == 0.0 {
                continue;
            }
            for (j, &c2) in u_pmf.iter().enumerate() {
                if c2 > 0.0 {
                    next[i + j] += p1 * (c2 / u_tot);
                }
            }
        }
        pmf = next;
        prev_sum += ng;
    }
    pmf
}

/// Jonckheere–Terpstra (1954) trend test across $k \ge 2$ ordered independent groups.
///
/// Computes $J$ in $O(N \log N)$ time with full 3-term Hollander–Wolfe–Chicken (2014,
/// eq. 6.19) tie-corrected variance, and uses exact $q$-binomial convolution for untied
/// samples with total size $N \le 30$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `groups.len() < 2` or any group is empty,
/// or [`SoError::NonFiniteInput`] on non-finite values.
pub fn jonckheere_terpstra_test(groups: &[&[f64]], alt: Alternative) -> SoResult<HypothesisTest> {
    let k = groups.len();
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "jonckheere_terpstra_test groups".to_owned(),
            required: 2,
            actual: k,
        });
    }
    let mut sizes = Vec::with_capacity(k);
    let mut total_n = 0usize;
    for (g_idx, grp) in groups.iter().enumerate() {
        validate_non_empty_finite(&format!("groups[{g_idx}]"), grp)?;
        sizes.push(grp.len());
        total_n += grp.len();
    }

    // Sort all (value, group) pairs and sweep with a Fenwick tree over group indices 0..k.
    let mut tagged: Vec<(f64, usize)> = Vec::with_capacity(total_n);
    for (g_idx, grp) in groups.iter().enumerate() {
        for &v in *grp {
            tagged.push((v, g_idx));
        }
    }
    tagged.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut bit = vec![0_usize; k + 1];
    let bit_add = |tree: &mut [usize], mut idx: usize, delta: usize| {
        idx += 1;
        while idx < tree.len() {
            tree[idx] += delta;
            idx += idx.isolate_lowest_one();
        }
    };
    let bit_sum = |tree: &[usize], mut idx: usize| -> usize {
        let mut s = 0usize;
        while idx > 0 {
            s += tree[idx];
            idx -= idx.isolate_lowest_one();
        }
        s
    };

    let mut j_stat = 0.0_f64;
    let mut tie_sizes: Vec<usize> = Vec::new();
    let mut block_counts = vec![0_usize; k];
    let mut touched = Vec::new();

    let mut start = 0usize;
    while start < total_n {
        let val = tagged[start].0;
        let mut end = start + 1;
        while end < total_n && tagged[end].0 == val {
            end += 1;
        }
        let t_cnt = end - start;
        if t_cnt > 1 {
            tie_sizes.push(t_cnt);
        }

        touched.clear();
        for &(_, g) in &tagged[start..end] {
            if block_counts[g] == 0 {
                touched.push(g);
            }
            block_counts[g] += 1;
        }
        touched.sort_unstable();

        // Strictly smaller values in earlier groups contribute +1 per pair.
        let mut earlier_in_block = 0usize;
        for &g in &touched {
            let cg = block_counts[g];
            let strictly_smaller_earlier = bit_sum(&bit, g);
            j_stat += (cg * strictly_smaller_earlier) as f64;
            j_stat += 0.5 * ((cg * earlier_in_block) as f64);
            earlier_in_block += cg;
        }

        for &g in &touched {
            bit_add(&mut bit, g, block_counts[g]);
            block_counts[g] = 0;
        }
        start = end;
    }

    let nf = total_n as f64;
    let sum_n2: f64 = sizes.iter().map(|&n| (n as f64) * (n as f64)).sum();
    let mean_j = 0.25 * (nf * nf - sum_n2);

    let p_value = if tie_sizes.is_empty() && total_n <= 30 {
        let pmf = jt_exact_pmf(&sizes);
        let j_int = (j_stat.round() as usize).min(pmf.len() - 1);
        let p_le: f64 = pmf[..=j_int].iter().sum();
        let p_ge: f64 = pmf[j_int..].iter().sum();
        match alt {
            Alternative::Greater => p_ge.clamp(0.0, 1.0),
            Alternative::Less => p_le.clamp(0.0, 1.0),
            Alternative::TwoSided => (2.0 * p_le.min(p_ge)).clamp(0.0, 1.0),
        }
    } else if total_n < 3 {
        1.0
    } else {
        let f1 = |x: f64| x * (x - 1.0) * (2.0 * x + 5.0);
        let f2 = |x: f64| x * (x - 1.0) * (x - 2.0);
        let f3 = |x: f64| x * (x - 1.0);

        let sum_g1: f64 = sizes.iter().map(|&n| f1(n as f64)).sum();
        let sum_t1: f64 = tie_sizes.iter().map(|&t| f1(t as f64)).sum();
        let sum_g2: f64 = sizes.iter().map(|&n| f2(n as f64)).sum();
        let sum_t2: f64 = tie_sizes.iter().map(|&t| f2(t as f64)).sum();
        let sum_g3: f64 = sizes.iter().map(|&n| f3(n as f64)).sum();
        let sum_t3: f64 = tie_sizes.iter().map(|&t| f3(t as f64)).sum();

        let term1 = (f1(nf) - sum_g1 - sum_t1) / 72.0;
        let term2 = (sum_g2 * sum_t2) / (36.0 * nf * (nf - 1.0) * (nf - 2.0));
        let term3 = (sum_g3 * sum_t3) / (8.0 * nf * (nf - 1.0));
        let var_j = term1 + term2 + term3;
        if var_j <= 0.0 || !var_j.is_finite() {
            1.0
        } else {
            let z = (j_stat - mean_j) / var_j.sqrt();
            let norm = Normal::standard();
            symmetric_p_value(norm.cdf(z), norm.sf(z), norm.sf(z.abs()), alt)
        }
    };

    Ok(HypothesisTest {
        test_name: "Jonckheere-Terpstra trend test".to_owned(),
        statistic: j_stat,
        p_value,
        df: None,
        alternative: alt,
        estimate: Some(j_stat),
        null_value: Some(mean_j),
        conf_int: None,
    })
}

/// Exact single-row Page $L_1 = \sum_{j=1}^k j \pi(j)$ distribution over all $k!$ permutations
/// ($k \le 8$), returned as `(min_l1, pmf)`.
fn page_row_exact_pmf(k: usize) -> (usize, Vec<f64>) {
    let min_l1: usize = (1..=k).map(|j| j * (k + 1 - j)).sum();
    let max_l1: usize = (1..=k).map(|j| j * j).sum();
    let mut counts = vec![0_u64; max_l1 - min_l1 + 1];

    let mut perm: Vec<usize> = (1..=k).collect();
    // Heap's non-recursive permutation algorithm.
    let mut c = vec![0_usize; k];
    let eval_l =
        |p: &[usize]| -> usize { p.iter().enumerate().map(|(idx, &r)| (idx + 1) * r).sum() };
    counts[eval_l(&perm) - min_l1] += 1;
    let mut i = 0usize;
    while i < k {
        if c[i] < i {
            if i.is_multiple_of(2) {
                perm.swap(0, i);
            } else {
                perm.swap(c[i], i);
            }
            counts[eval_l(&perm) - min_l1] += 1;
            c[i] += 1;
            i = 0;
        } else {
            c[i] = 0;
            i += 1;
        }
    }
    let total: f64 = counts.iter().map(|&v| v as f64).sum();
    let pmf: Vec<f64> = counts.into_iter().map(|v| (v as f64) / total).collect();
    (min_l1, pmf)
}

fn convolve_pmf(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &pa) in a.iter().enumerate() {
        if pa == 0.0 {
            continue;
        }
        for (j, &pb) in b.iter().enumerate() {
            if pb != 0.0 {
                out[i + j] += pa * pb;
            }
        }
    }
    out
}

/// Page's (1963) ordered-treatment trend test for $n \ge 1$ blocks (rows) across $k \ge 3$
/// ordered treatments (columns).
///
/// Uses exact Odeh (1977) $k!$-row convolution DP when untied and $k \le 8, n \le 20$, and
/// exact tie-aware row-rank variance $\sigma_L^2 = \frac{k(k^2 - 1)}{12(k - 1)} \sum_{i,j} (R_{ij} - \frac{k+1}{2})^2$
/// for normal approximation otherwise.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows == 0` or `ncols < 3`, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn page_trend_test(data: MatRef<'_, f64>) -> SoResult<HypothesisTest> {
    let n = data.nrows();
    let k = data.ncols();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "page_trend_test blocks".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if k < 3 {
        return Err(SoError::InsufficientObservations {
            context: "page_trend_test treatments".to_owned(),
            required: 3,
            actual: k,
        });
    }
    validate_finite_mat("data", data)?;

    let nf = n as f64;
    let kf = k as f64;
    let mid_rank = 0.5 * (kf + 1.0);
    let mut row_buf = vec![0.0_f64; k];
    let mut l_sum = NeumaierSum::new();
    let mut rank_ss = NeumaierSum::new();
    let mut any_ties = false;

    for i in 0..n {
        for (j, slot) in row_buf.iter_mut().enumerate() {
            *slot = data[(i, j)];
        }
        let (ranks, tie_sum) = rank_average_and_tie_sum(&row_buf);
        if tie_sum > 0.0 {
            any_ties = true;
        }
        for (j, &r) in ranks.iter().enumerate() {
            l_sum.add(((j + 1) as f64) * r);
            let d = r - mid_rank;
            rank_ss.add(d * d);
        }
    }

    let l_stat = l_sum.sum();
    let mean_l = 0.25 * nf * kf * (kf + 1.0) * (kf + 1.0);

    let p_value = if !any_ties && k <= 8 && n <= 20 {
        let (min_l1, row_pmf) = page_row_exact_pmf(k);
        let mut total_pmf = row_pmf.clone();
        for _ in 1..n {
            total_pmf = convolve_pmf(&total_pmf, &row_pmf);
        }
        let min_tot = n * min_l1;
        let l_int = l_stat.round() as usize;
        if l_int <= min_tot {
            1.0
        } else {
            let offset = l_int - min_tot;
            if offset >= total_pmf.len() {
                0.0
            } else {
                total_pmf[offset..].iter().sum::<f64>().clamp(0.0, 1.0)
            }
        }
    } else {
        let var_l = (kf * (kf * kf - 1.0) / (12.0 * (kf - 1.0))) * rank_ss.sum();
        if var_l <= 0.0 || !var_l.is_finite() {
            1.0
        } else {
            let z = (l_stat - mean_l) / var_l.sqrt();
            norm_sf(z).clamp(0.0, 1.0)
        }
    };

    Ok(HypothesisTest {
        test_name: "Page's L trend test".to_owned(),
        statistic: l_stat,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(l_stat),
        null_value: Some(mean_l),
        conf_int: None,
    })
}

// ============================================================================
// 3. Missing TOST Equivalence Variants (reusing TostResult)
// ============================================================================

/// One-sample Two One-Sided Tests (TOST) for mean equivalence $H_1: \mathrm{low} < \mu < \mathrm{high}$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `x.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `low >= high` or sample standard error is zero.
pub fn tost_1samp(x: &[f64], low: f64, high: f64) -> SoResult<TostResult> {
    validate_min_len_finite("tost_1samp", "x", x, 2)?;
    validate_finite_scalar("low", low)?;
    validate_finite_scalar("high", high)?;
    if low >= high {
        return Err(SoError::InvalidInput(format!(
            "tost_1samp requires low < high, got [{low}, {high}]"
        )));
    }
    let nf = x.len() as f64;
    let df = nf - 1.0;
    let (mu, sse) = mean_and_sse(x);
    let se = (sse / (df * nf)).sqrt();
    if se <= 0.0 || !se.is_finite() {
        return Err(SoError::InvalidInput(
            "tost_1samp: sample standard error is zero".to_owned(),
        ));
    }

    let dist = StudentT::new(df)?;
    let t_low = (mu - low) / se;
    let p_low = dist.sf(t_low).clamp(0.0, 1.0);
    let t_high = (mu - high) / se;
    let p_high = dist.cdf(t_high).clamp(0.0, 1.0);

    Ok(TostResult {
        p_value: p_low.max(p_high),
        lower_test: HypothesisTest {
            test_name: "One-sample TOST lower-bound t-test".to_owned(),
            statistic: t_low,
            p_value: p_low,
            df: Some(df),
            alternative: Alternative::Greater,
            estimate: Some(mu),
            null_value: Some(low),
            conf_int: None,
        },
        upper_test: HypothesisTest {
            test_name: "One-sample TOST upper-bound t-test".to_owned(),
            statistic: t_high,
            p_value: p_high,
            df: Some(df),
            alternative: Alternative::Less,
            estimate: Some(mu),
            null_value: Some(high),
            conf_int: None,
        },
        mean_diff: mu,
        low,
        high,
    })
}

/// Paired-sample TOST equivalence test on differences $d_i = x_i - y_i$ for
/// $H_1: \mathrm{low} < \mu_d < \mathrm{high}$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `x.len() != y.len()`, or propagates errors
/// from [`tost_1samp`].
pub fn tost_paired(x: &[f64], y: &[f64], low: f64, high: f64) -> SoResult<TostResult> {
    validate_same_len_finite("tost_paired", "x", x, "y", y, 2)?;
    let diffs: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
    let mut res = tost_1samp(&diffs, low, high)?;
    res.lower_test.test_name = "Paired TOST lower-bound t-test".to_owned();
    res.upper_test.test_name = "Paired TOST upper-bound t-test".to_owned();
    Ok(res)
}

/// Two-proportion TOST equivalence test for $H_1: \mathrm{low} < p_1 - p_2 < \mathrm{high}$
/// using unpooled Wald standard error.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if either `n == 0`, `count > n`, `low >= high`, or
/// the unpooled standard error is zero; or [`SoError::NonFiniteInput`] on non-finite margins.
pub fn tost_two_proportions(
    count1: u64,
    n1: u64,
    count2: u64,
    n2: u64,
    low: f64,
    high: f64,
) -> SoResult<TostResult> {
    if n1 == 0 || n2 == 0 {
        return Err(SoError::InvalidInput(
            "tost_two_proportions requires n1 >= 1 and n2 >= 1".to_owned(),
        ));
    }
    if count1 > n1 || count2 > n2 {
        return Err(SoError::InvalidInput(
            "tost_two_proportions requires count <= n for both arms".to_owned(),
        ));
    }
    validate_finite_scalar("low", low)?;
    validate_finite_scalar("high", high)?;
    if low >= high {
        return Err(SoError::InvalidInput(format!(
            "tost_two_proportions requires low < high, got [{low}, {high}]"
        )));
    }

    let p1 = (count1 as f64) / (n1 as f64);
    let p2 = (count2 as f64) / (n2 as f64);
    let diff = p1 - p2;
    let var = p1 * (1.0 - p1) / (n1 as f64) + p2 * (1.0 - p2) / (n2 as f64);
    if var <= 0.0 || !var.is_finite() {
        return Err(SoError::InvalidInput(
            "tost_two_proportions: unpooled Wald standard error is zero".to_owned(),
        ));
    }
    let se = var.sqrt();
    let z_low = (diff - low) / se;
    let p_low = norm_sf(z_low).clamp(0.0, 1.0);
    let z_high = (diff - high) / se;
    let p_high = norm_cdf(z_high).clamp(0.0, 1.0);

    Ok(TostResult {
        p_value: p_low.max(p_high),
        lower_test: HypothesisTest {
            test_name: "Two-proportion TOST lower-bound z-test".to_owned(),
            statistic: z_low,
            p_value: p_low,
            df: None,
            alternative: Alternative::Greater,
            estimate: Some(diff),
            null_value: Some(low),
            conf_int: None,
        },
        upper_test: HypothesisTest {
            test_name: "Two-proportion TOST upper-bound z-test".to_owned(),
            statistic: z_high,
            p_value: p_high,
            df: None,
            alternative: Alternative::Less,
            estimate: Some(diff),
            null_value: Some(high),
            conf_int: None,
        },
        mean_diff: diff,
        low,
        high,
    })
}

/// Correlation TOST equivalence test for $H_1: \mathrm{low} < \rho < \mathrm{high}$ via
/// Fisher's $z = \operatorname{artanh}(r)$ transformation ($\mathrm{SE}_z = 1/\sqrt{n - 3}$).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `n < 4`, [`SoError::NonFiniteInput`] on
/// non-finite inputs, or [`SoError::InvalidInput`] if `r`, `low`, or `high` is outside
/// `(-1, 1)` or `low >= high`.
pub fn tost_correlation(r: f64, n: usize, low: f64, high: f64) -> SoResult<TostResult> {
    if n < 4 {
        return Err(SoError::InsufficientObservations {
            context: "tost_correlation".to_owned(),
            required: 4,
            actual: n,
        });
    }
    validate_finite_scalar("r", r)?;
    validate_finite_scalar("low", low)?;
    validate_finite_scalar("high", high)?;
    if !(-1.0 < r && r < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "tost_correlation requires r strictly in (-1, 1), got {r}"
        )));
    }
    if !(-1.0 < low && low < high && high < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "tost_correlation requires -1 < low < high < 1, got [{low}, {high}]"
        )));
    }

    let z_r = r.atanh();
    let z_lo = low.atanh();
    let z_hi = high.atanh();
    let se_z = 1.0 / ((n - 3) as f64).sqrt();

    let stat_low = (z_r - z_lo) / se_z;
    let p_low = norm_sf(stat_low).clamp(0.0, 1.0);
    let stat_high = (z_r - z_hi) / se_z;
    let p_high = norm_cdf(stat_high).clamp(0.0, 1.0);

    Ok(TostResult {
        p_value: p_low.max(p_high),
        lower_test: HypothesisTest {
            test_name: "Correlation TOST lower-bound Fisher-z test".to_owned(),
            statistic: stat_low,
            p_value: p_low,
            df: None,
            alternative: Alternative::Greater,
            estimate: Some(r),
            null_value: Some(low),
            conf_int: None,
        },
        upper_test: HypothesisTest {
            test_name: "Correlation TOST upper-bound Fisher-z test".to_owned(),
            statistic: stat_high,
            p_value: p_high,
            df: None,
            alternative: Alternative::Less,
            estimate: Some(r),
            null_value: Some(high),
            conf_int: None,
        },
        mean_diff: r,
        low,
        high,
    })
}

// ============================================================================
// 4. Exact Noncentral Power & Sample Size
// ============================================================================

fn power_one_sample_continuous(nf: f64, d: f64, alpha: f64, alt: Alternative) -> SoResult<f64> {
    let df = nf - 1.0;
    let delta = d * nf.sqrt();
    let t_dist = StudentT::new(df)?;
    let p = match alt {
        Alternative::TwoSided => {
            let crit = t_dist.isf(0.5 * alpha);
            // Cancellation-free via symmetry: P(T > c; df, delta) = P(T < -c; df, -delta).
            nct_cdf(-crit, df, -delta) + nct_cdf(-crit, df, delta)
        }
        Alternative::Greater => {
            let crit = t_dist.isf(alpha);
            nct_cdf(-crit, df, -delta)
        }
        Alternative::Less => {
            let crit = t_dist.ppf(alpha);
            nct_cdf(crit, df, delta)
        }
    };
    Ok(p.clamp(0.0, 1.0))
}

/// Exact power of a one-sample $t$-test with sample size `n >= 2` and standardized effect
/// size `d` ($\delta = d \sqrt{n}$, $\nu = n - 1$) via [`nct_cdf`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n < 2` or `alpha` is outside `(0, 1)`, or
/// [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn power_one_sample_mean(n: usize, d: f64, alpha: f64, alt: Alternative) -> SoResult<f64> {
    if n < 2 {
        return Err(SoError::InvalidInput(format!(
            "power_one_sample_mean requires n >= 2, got {n}"
        )));
    }
    validate_finite_scalar("d", d)?;
    validate_alpha("alpha", alpha)?;
    power_one_sample_continuous(n as f64, d, alpha, alt)
}

/// Exact power of a paired-sample $t$-test with `n >= 2` pairs and Cohen's $d_z = \mu_d / \sigma_d$.
///
/// # Errors
///
/// Propagates validation errors from [`power_one_sample_mean`].
pub fn power_paired_mean(n: usize, d: f64, alpha: f64, alt: Alternative) -> SoResult<f64> {
    power_one_sample_mean(n, d, alpha, alt)
}

fn power_anova_continuous(k: usize, nf: f64, f: f64, alpha: f64) -> SoResult<f64> {
    let kf = k as f64;
    let d1 = kf - 1.0;
    let d2 = kf * (nf - 1.0);
    let lambda = kf * nf * f * f;
    let f_crit = FisherF::new(d1, d2)?.isf(alpha);
    Ok(ncf_sf(f_crit, d1, d2, lambda).clamp(0.0, 1.0))
}

/// Exact power of a balanced one-way ANOVA $F$-test across `k >= 2` groups of `n_per_group >= 2`
/// observations with Cohen's $f \ge 0$ ($\lambda = k n f^2$) via [`ncf_sf`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k < 2`, `n_per_group < 2`, `f < 0`, or `alpha` is
/// outside `(0, 1)`, or [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn power_anova_oneway(k: usize, n_per_group: usize, f: f64, alpha: f64) -> SoResult<f64> {
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "power_anova_oneway requires k >= 2, got {k}"
        )));
    }
    if n_per_group < 2 {
        return Err(SoError::InvalidInput(format!(
            "power_anova_oneway requires n_per_group >= 2, got {n_per_group}"
        )));
    }
    validate_finite_scalar("f", f)?;
    if f < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "power_anova_oneway requires f >= 0, got {f}"
        )));
    }
    validate_alpha("alpha", alpha)?;
    power_anova_continuous(k, n_per_group as f64, f, alpha)
}

fn power_chi2_continuous(nf: f64, df: usize, w: f64, alpha: f64) -> SoResult<f64> {
    let df_f = df as f64;
    let lambda = nf * w * w;
    let crit = ChiSquared::new(df_f)?.isf(alpha);
    Ok(nchisq_sf(crit, df_f, lambda).clamp(0.0, 1.0))
}

/// Exact power of a Pearson $\chi^2$ goodness-of-fit / contingency test with sample size `n >= 1`,
/// degrees of freedom `df >= 1`, and Cohen's effect size $w \ge 0$ ($\lambda = n w^2$) via [`nchisq_sf`].
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n == 0`, `df == 0`, `w < 0`, or `alpha` is outside
/// `(0, 1)`, or [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn power_chi2_gof(n: usize, df: usize, w: f64, alpha: f64) -> SoResult<f64> {
    if n == 0 {
        return Err(SoError::InvalidInput(
            "power_chi2_gof requires n >= 1".to_owned(),
        ));
    }
    if df == 0 {
        return Err(SoError::InvalidInput(
            "power_chi2_gof requires df >= 1".to_owned(),
        ));
    }
    validate_finite_scalar("w", w)?;
    if w < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "power_chi2_gof requires w >= 0, got {w}"
        )));
    }
    validate_alpha("alpha", alpha)?;
    power_chi2_continuous(n as f64, df, w, alpha)
}

fn power_correlation_continuous(nf: f64, r: f64, alpha: f64, alt: Alternative) -> SoResult<f64> {
    let df = nf - 2.0;
    let root_n3 = (nf - 3.0).sqrt();
    let t_dist = StudentT::new(df)?;
    let p = match alt {
        Alternative::TwoSided => {
            let t_crit = t_dist.isf(0.5 * alpha);
            let r_c = t_crit / (t_crit * t_crit + df).sqrt();
            let z_rc = r_c.atanh() * root_n3;
            let ra = r.abs();
            let mu_z = (ra.atanh() + ra / (2.0 * (nf - 1.0))) * root_n3;
            norm_sf(z_rc - mu_z) + norm_cdf(-z_rc - mu_z)
        }
        Alternative::Greater => {
            let t_crit = t_dist.isf(alpha);
            let r_c = t_crit / (t_crit * t_crit + df).sqrt();
            let z_rc = r_c.atanh() * root_n3;
            let mu_z = (r.atanh() + r / (2.0 * (nf - 1.0))) * root_n3;
            norm_sf(z_rc - mu_z)
        }
        Alternative::Less => {
            let t_crit = t_dist.isf(alpha);
            let r_c = t_crit / (t_crit * t_crit + df).sqrt();
            let z_rc = r_c.atanh() * root_n3;
            let mu_z = ((-r).atanh() + (-r) / (2.0 * (nf - 1.0))) * root_n3;
            norm_sf(z_rc - mu_z)
        }
    };
    Ok(p.clamp(0.0, 1.0))
}

/// Exact power of a Pearson correlation test ($n \ge 4$, $r \in (-1, 1)$) matching Cohen
/// (1988) and R `pwr::pwr.r.test`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `n < 4`, `r` is outside `(-1, 1)`, or `alpha` is
/// outside `(0, 1)`, or [`SoError::NonFiniteInput`] on non-finite inputs.
pub fn power_correlation(n: usize, r: f64, alpha: f64, alt: Alternative) -> SoResult<f64> {
    if n < 4 {
        return Err(SoError::InvalidInput(format!(
            "power_correlation requires n >= 4, got {n}"
        )));
    }
    validate_finite_scalar("r", r)?;
    if !(-1.0 < r && r < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "power_correlation requires r strictly in (-1, 1), got {r}"
        )));
    }
    validate_alpha("alpha", alpha)?;
    power_correlation_continuous(n as f64, r, alpha, alt)
}

fn invert_monotone_sample_size<Fc, Fd>(
    ctx: &str,
    min_n: usize,
    init_hi: f64,
    target_power: f64,
    cont_power: Fc,
    disc_power: Fd,
) -> SoResult<usize>
where
    Fc: Fn(f64) -> SoResult<f64>,
    Fd: Fn(usize) -> SoResult<f64>,
{
    if disc_power(min_n)? >= target_power {
        return Ok(min_n);
    }
    let lo_f = min_n as f64;
    let mut hi_f = init_hi.max(lo_f + 2.0);
    while cont_power(hi_f)? < target_power {
        hi_f *= 2.0;
        if hi_f > 1e8 {
            return Err(SoError::ConvergenceFailure {
                algorithm: ctx.to_owned(),
                iterations: 32,
                detail: "required sample size exceeds 1e8".to_owned(),
            });
        }
    }
    let root = brent_root_try(
        |nf| Ok(cont_power(nf)? - target_power),
        lo_f,
        hi_f,
        1e-6,
        100,
    )?;
    let mut n = (root.ceil() as usize).max(min_n);
    while n > min_n && disc_power(n - 1)? >= target_power {
        n -= 1;
    }
    while disc_power(n)? < target_power {
        n += 1;
    }
    Ok(n)
}

fn validate_signed_effect(ctx: &str, effect: f64, alt: Alternative) -> SoResult<()> {
    match alt {
        Alternative::TwoSided if effect == 0.0 => Err(SoError::InvalidInput(format!(
            "{ctx} requires non-zero effect size"
        ))),
        Alternative::Greater if effect <= 0.0 => Err(SoError::InvalidInput(format!(
            "{ctx} (Greater) requires effect > 0"
        ))),
        Alternative::Less if effect >= 0.0 => Err(SoError::InvalidInput(format!(
            "{ctx} (Less) requires effect < 0"
        ))),
        _ => Ok(()),
    }
}

/// Minimum sample size $n \ge 2$ for a one-sample $t$-test to achieve at least `power`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `power <= alpha`, `d` violates `alt`, or inputs are
/// out of domain.
pub fn sample_size_one_sample_mean(
    d: f64,
    alpha: f64,
    power: f64,
    alt: Alternative,
) -> SoResult<usize> {
    validate_finite_scalar("d", d)?;
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_one_sample_mean requires power ({power}) > alpha ({alpha})"
        )));
    }
    validate_signed_effect("sample_size_one_sample_mean", d, alt)?;
    let z_a = match alt {
        Alternative::TwoSided => norm_isf(0.5 * alpha),
        Alternative::Greater | Alternative::Less => norm_isf(alpha),
    };
    let z_b = norm_ppf(power);
    let init = ((z_a + z_b) / d).powi(2) + 4.0;
    invert_monotone_sample_size(
        "sample_size_one_sample_mean",
        2,
        init,
        power,
        |nf| power_one_sample_continuous(nf, d, alpha, alt),
        |n| power_one_sample_mean(n, d, alpha, alt),
    )
}

/// Minimum number of pairs $n \ge 2$ for a paired $t$-test to achieve at least `power`.
///
/// # Errors
///
/// Propagates validation and convergence errors from [`sample_size_one_sample_mean`].
pub fn sample_size_paired_mean(
    d: f64,
    alpha: f64,
    power: f64,
    alt: Alternative,
) -> SoResult<usize> {
    sample_size_one_sample_mean(d, alpha, power, alt)
}

/// Minimum per-group sample size $n \ge 2$ for a balanced `k`-group one-way ANOVA $F$-test
/// with Cohen's $f > 0$ to achieve at least `power`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k < 2`, `f <= 0`, or `power <= alpha`.
pub fn sample_size_anova_oneway(k: usize, f: f64, alpha: f64, power: f64) -> SoResult<usize> {
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "sample_size_anova_oneway requires k >= 2, got {k}"
        )));
    }
    validate_positive("f", f)?;
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_anova_oneway requires power ({power}) > alpha ({alpha})"
        )));
    }
    let init = (8.0 / (f * f)).max(4.0);
    invert_monotone_sample_size(
        "sample_size_anova_oneway",
        2,
        init,
        power,
        |nf| power_anova_continuous(k, nf, f, alpha),
        |n| power_anova_oneway(k, n, f, alpha),
    )
}

/// Minimum total sample size $N \ge 1$ for a $\chi^2$ test (`df >= 1`, Cohen's $w > 0$) to
/// achieve at least `power`.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `df == 0`, `w <= 0`, or `power <= alpha`.
pub fn sample_size_chi2_gof(df: usize, w: f64, alpha: f64, power: f64) -> SoResult<usize> {
    if df == 0 {
        return Err(SoError::InvalidInput(
            "sample_size_chi2_gof requires df >= 1".to_owned(),
        ));
    }
    validate_positive("w", w)?;
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_chi2_gof requires power ({power}) > alpha ({alpha})"
        )));
    }
    let init = (((df as f64).sqrt() + 3.0) / w).powi(2).max(4.0);
    invert_monotone_sample_size(
        "sample_size_chi2_gof",
        1,
        init,
        power,
        |nf| power_chi2_continuous(nf, df, w, alpha),
        |n| power_chi2_gof(n, df, w, alpha),
    )
}

/// Minimum sample size $n \ge 4$ for a Pearson correlation test ($r \in (-1, 1)$) to achieve
/// at least `power` (matching R `pwr::pwr.r.test`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `r` is outside `(-1, 1)`, violates `alt`, or
/// `power <= alpha`.
pub fn sample_size_correlation(
    r: f64,
    alpha: f64,
    power: f64,
    alt: Alternative,
) -> SoResult<usize> {
    validate_finite_scalar("r", r)?;
    if !(-1.0 < r && r < 1.0) {
        return Err(SoError::InvalidInput(format!(
            "sample_size_correlation requires r strictly in (-1, 1), got {r}"
        )));
    }
    validate_alpha("alpha", alpha)?;
    validate_alpha("power", power)?;
    if power <= alpha {
        return Err(SoError::InvalidInput(format!(
            "sample_size_correlation requires power ({power}) > alpha ({alpha})"
        )));
    }
    validate_signed_effect("sample_size_correlation", r, alt)?;
    let z_a = match alt {
        Alternative::TwoSided => norm_isf(0.5 * alpha),
        Alternative::Greater | Alternative::Less => norm_isf(alpha),
    };
    let z_b = norm_ppf(power);
    let zr = r.abs().atanh();
    let init = ((z_a + z_b) / zr).powi(2) + 5.0;
    invert_monotone_sample_size(
        "sample_size_correlation",
        4,
        init,
        power,
        |nf| power_correlation_continuous(nf, r, alpha, alt),
        |n| power_correlation(n, r, alpha, alt),
    )
}

// ============================================================================
// 5. Psychometrics & Reliability (ICC, Cronbach alpha, Krippendorff alpha)
// ============================================================================

/// Shrout & Fleiss (1979) / McGraw & Wong (1996) Intraclass Correlation Coefficient form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IccType {
    /// One-way random effects, single rater: `ICC(1, 1)`.
    Icc11,
    /// One-way random effects, average of $k$ raters: `ICC(1, k)`.
    Icc1k,
    /// Two-way random effects, absolute agreement, single rater: `ICC(2, 1)` / `ICC(A, 1)`.
    Icc21,
    /// Two-way random effects, absolute agreement, average of $k$ raters: `ICC(2, k)` / `ICC(A, k)`.
    Icc2k,
    /// Two-way mixed effects, consistency, single rater: `ICC(3, 1)` / `ICC(C, 1)`.
    Icc31,
    /// Two-way mixed effects, consistency, average of $k$ raters: `ICC(3, k)` / `ICC(C, k)`.
    Icc3k,
}

/// Result returned by [`icc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IccResult {
    /// Requested ICC variant.
    pub icc_type: IccType,
    /// Point estimate of the intraclass correlation coefficient.
    pub icc: f64,
    /// ANOVA $F$-statistic testing $H_0: \mathrm{ICC} = 0$.
    pub f_stat: f64,
    /// Numerator degrees of freedom.
    pub df1: f64,
    /// Denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail $p$-value testing $H_0: \mathrm{ICC} = 0$.
    pub p_value: f64,
    /// Exact $F$ (or McGraw–Wong Satterthwaite for `ICC(2,*)`) $(1 - \alpha)$ confidence interval.
    pub conf_int: ConfInt,
    /// Number of subjects/targets (rows $n$).
    pub n_subjects: usize,
    /// Number of raters/judges (columns $k$).
    pub n_raters: usize,
}

/// Compute any of the 6 Shrout–Fleiss / McGraw–Wong Intraclass Correlation Coefficients
/// (`ICC(1,1)`..`ICC(3,k)`) with exact $F$ / Satterthwaite confidence intervals on an
/// $n \times k$ subject-by-rater matrix (`n >= 2, k >= 2`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows < 2` or `ncols < 2`,
/// [`SoError::NonFiniteInput`] on non-finite ratings, or [`SoError::InvalidInput`] on
/// invalid `alpha` or degenerate zero-variance ratings.
pub fn icc(ratings: MatRef<'_, f64>, icc_type: IccType, alpha: f64) -> SoResult<IccResult> {
    let n = ratings.nrows();
    let k = ratings.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "icc subjects".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "icc raters".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("ratings", ratings)?;
    validate_alpha("alpha", alpha)?;

    let nf = n as f64;
    let kf = k as f64;

    let mut row_means = vec![0.0_f64; n];
    let mut col_means = vec![0.0_f64; k];
    let mut grand_sum = NeumaierSum::new();
    for i in 0..n {
        let mut r_sum = NeumaierSum::new();
        for j in 0..k {
            let v = ratings[(i, j)];
            r_sum.add(v);
            col_means[j] += v;
            grand_sum.add(v);
        }
        row_means[i] = r_sum.sum() / kf;
    }
    for cm in &mut col_means {
        *cm /= nf;
    }
    let grand_mean = grand_sum.sum() / (nf * kf);

    let mut ssr = NeumaierSum::new();
    for &rm in &row_means {
        let d = rm - grand_mean;
        ssr.add(kf * d * d);
    }
    let mut ssc = NeumaierSum::new();
    for &cm in &col_means {
        let d = cm - grand_mean;
        ssc.add(nf * d * d);
    }
    let mut sst = NeumaierSum::new();
    for i in 0..n {
        for j in 0..k {
            let d = ratings[(i, j)] - grand_mean;
            sst.add(d * d);
        }
    }

    let ssr_v = ssr.sum();
    let ssc_v = ssc.sum();
    let sst_v = sst.sum();
    let sse_v = (sst_v - ssr_v - ssc_v).max(0.0);
    let ssw_v = (sst_v - ssr_v).max(0.0);

    let df_r = nf - 1.0;
    let df_c = kf - 1.0;
    let df_e = (nf - 1.0) * (kf - 1.0);
    let df_w = nf * (kf - 1.0);

    let msr = ssr_v / df_r;
    let msc = ssc_v / df_c;
    let mse = sse_v / df_e;
    let msw = ssw_v / df_w;

    let half_alpha = 0.5 * alpha;
    let icc21_bounds = |icc21_val: f64| -> SoResult<(f64, f64)> {
        if mse <= 0.0 {
            return Ok((icc21_val, icc21_val));
        }
        let fj = msc / mse;
        let denom_r = (1.0 - icc21_val).max(1e-12);
        let a = (kf * icc21_val) / (nf * denom_r);
        let b = 1.0 + (kf * icc21_val * (nf - 1.0)) / (nf * denom_r);
        let num_v = (a * fj + b).powi(2);
        let den_v = (a * fj).powi(2) / df_c + (b * b) / df_e;
        let v = if den_v > 0.0 {
            (num_v / den_v).max(1.0)
        } else {
            df_e
        };
        let f_star = FisherF::new(df_r, v)?.isf(half_alpha);
        let f_dstar = FisherF::new(v, df_r)?.isf(half_alpha);
        let l1 = (nf * (msr - f_star * mse))
            / (f_star * (kf * msc + (kf * nf - kf - nf) * mse) + nf * msr);
        let u1 = (nf * (f_dstar * msr - mse))
            / (kf * msc + (kf * nf - kf - nf) * mse + nf * f_dstar * msr);
        Ok((l1.min(u1), u1.max(l1)))
    };

    let (icc_val, f_stat, df1, df2, lo, hi) = match icc_type {
        IccType::Icc11 => {
            let denom = msr + (kf - 1.0) * msw;
            if denom <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: zero total variance in ratings".to_owned(),
                ));
            }
            let val = (msr - msw) / denom;
            let f = if msw > 0.0 { msr / msw } else { f64::INFINITY };
            let (lo, hi) = if f.is_finite() {
                let fl = f / FisherF::new(df_r, df_w)?.isf(half_alpha);
                let fu = f * FisherF::new(df_w, df_r)?.isf(half_alpha);
                ((fl - 1.0) / (fl + kf - 1.0), (fu - 1.0) / (fu + kf - 1.0))
            } else {
                (1.0, 1.0)
            };
            (val, f, df_r, df_w, lo, hi)
        }
        IccType::Icc1k => {
            if msr <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: zero between-subject variance (MSR == 0)".to_owned(),
                ));
            }
            let val = (msr - msw) / msr;
            let f = if msw > 0.0 { msr / msw } else { f64::INFINITY };
            let (lo, hi) = if f.is_finite() {
                let fl = f / FisherF::new(df_r, df_w)?.isf(half_alpha);
                let fu = f * FisherF::new(df_w, df_r)?.isf(half_alpha);
                (1.0 - 1.0 / fl, 1.0 - 1.0 / fu)
            } else {
                (1.0, 1.0)
            };
            (val, f, df_r, df_w, lo, hi)
        }
        IccType::Icc31 => {
            let denom = msr + (kf - 1.0) * mse;
            if denom <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: zero variance in ratings".to_owned(),
                ));
            }
            let val = (msr - mse) / denom;
            let f = if mse > 0.0 { msr / mse } else { f64::INFINITY };
            let (lo, hi) = if f.is_finite() {
                let fl = f / FisherF::new(df_r, df_e)?.isf(half_alpha);
                let fu = f * FisherF::new(df_e, df_r)?.isf(half_alpha);
                ((fl - 1.0) / (fl + kf - 1.0), (fu - 1.0) / (fu + kf - 1.0))
            } else {
                (1.0, 1.0)
            };
            (val, f, df_r, df_e, lo, hi)
        }
        IccType::Icc3k => {
            if msr <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: zero between-subject variance (MSR == 0)".to_owned(),
                ));
            }
            let val = (msr - mse) / msr;
            let f = if mse > 0.0 { msr / mse } else { f64::INFINITY };
            let (lo, hi) = if f.is_finite() {
                let fl = f / FisherF::new(df_r, df_e)?.isf(half_alpha);
                let fu = f * FisherF::new(df_e, df_r)?.isf(half_alpha);
                (1.0 - 1.0 / fl, 1.0 - 1.0 / fu)
            } else {
                (1.0, 1.0)
            };
            (val, f, df_r, df_e, lo, hi)
        }
        IccType::Icc21 => {
            let denom = msr + (kf - 1.0) * mse + (kf / nf) * (msc - mse);
            if denom <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: degenerate denominator for ICC(2,1)".to_owned(),
                ));
            }
            let val = (msr - mse) / denom;
            let f = if mse > 0.0 { msr / mse } else { f64::INFINITY };
            let (lo, hi) = icc21_bounds(val)?;
            (val, f, df_r, df_e, lo, hi)
        }
        IccType::Icc2k => {
            let denom_21 = msr + (kf - 1.0) * mse + (kf / nf) * (msc - mse);
            let denom_2k = msr + (msc - mse) / nf;
            if denom_21 <= 0.0 || denom_2k <= 0.0 {
                return Err(SoError::InvalidInput(
                    "icc: degenerate denominator for ICC(2,k)".to_owned(),
                ));
            }
            let val21 = (msr - mse) / denom_21;
            let val = (msr - mse) / denom_2k;
            let f = if mse > 0.0 { msr / mse } else { f64::INFINITY };
            let (l1, u1) = icc21_bounds(val21)?;
            let sb = |r: f64| -> f64 { (kf * r) / (1.0 + (kf - 1.0) * r) };
            let lo = sb(l1);
            let hi = sb(u1);
            (val, f, df_r, df_e, lo.min(hi), hi.max(lo))
        }
    };

    let p_value = if f_stat.is_finite() {
        FisherF::new(df1, df2)?.sf(f_stat.max(0.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let conf_int = ConfInt::new(lo.min(hi), hi.max(lo), 1.0 - alpha)?;

    Ok(IccResult {
        icc_type,
        icc: icc_val,
        f_stat,
        df1,
        df2,
        p_value,
        conf_int,
        n_subjects: n,
        n_raters: k,
    })
}

/// Result returned by [`cronbach_alpha`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CronbachAlphaResult {
    /// Cronbach's internal consistency coefficient $\hat{\alpha}$.
    pub alpha: f64,
    /// Exact Feldt (1965) $(1 - \text{sig\_level})$ confidence interval.
    pub conf_int: ConfInt,
    /// Number of respondents / subjects $n$.
    pub n_obs: usize,
    /// Number of scale items $k$.
    pub n_items: usize,
}

/// Cronbach's $\alpha$ internal consistency reliability with exact Feldt (1965) $F$
/// confidence interval on an $n \times k$ respondent-by-item matrix (`n >= 2, k >= 2`).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows < 2` or `ncols < 2`,
/// [`SoError::NonFiniteInput`] on non-finite values, or [`SoError::InvalidInput`] if
/// `sig_level` is outside `(0, 1)` or total score variance is zero.
pub fn cronbach_alpha(items: MatRef<'_, f64>, sig_level: f64) -> SoResult<CronbachAlphaResult> {
    let n = items.nrows();
    let k = items.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cronbach_alpha respondents".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cronbach_alpha items".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("items", items)?;
    validate_alpha("sig_level", sig_level)?;

    let df_n = (n - 1) as f64;
    let mut sum_item_vars = NeumaierSum::new();
    let mut col_buf = vec![0.0_f64; n];
    for j in 0..k {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            *slot = items[(i, j)];
        }
        let (_, sse) = mean_and_sse(&col_buf);
        sum_item_vars.add(sse / df_n);
    }

    let mut totals = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = NeumaierSum::new();
        for j in 0..k {
            s.add(items[(i, j)]);
        }
        totals[i] = s.sum();
    }
    let (_, sse_tot) = mean_and_sse(&totals);
    let var_tot = sse_tot / df_n;
    if var_tot <= 0.0 || !var_tot.is_finite() {
        return Err(SoError::InvalidInput(
            "cronbach_alpha: total score variance is zero".to_owned(),
        ));
    }

    let kf = k as f64;
    let alpha_hat = (kf / (kf - 1.0)) * (1.0 - sum_item_vars.sum() / var_tot);

    let f_dist = FisherF::new(df_n, df_n * (kf - 1.0))?;
    let f_hi = f_dist.isf(0.5 * sig_level);
    let f_lo = f_dist.ppf(0.5 * sig_level);
    let c1 = 1.0 - (1.0 - alpha_hat) * f_hi;
    let c2 = 1.0 - (1.0 - alpha_hat) * f_lo;
    let conf_int = ConfInt::new(c1.min(c2), c1.max(c2), 1.0 - sig_level)?;

    Ok(CronbachAlphaResult {
        alpha: alpha_hat,
        conf_int,
        n_obs: n,
        n_items: k,
    })
}

/// Measurement level metric for [`krippendorff_alpha`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KrippendorffScale {
    /// Nominal identity metric ($\delta^2 = \mathbf{1}(a \ne b)$).
    #[default]
    Nominal,
    /// Ordinal cumulative rank metric.
    Ordinal,
    /// Interval squared-difference metric $(v_a - v_b)^2$.
    Interval,
    /// Ratio relative squared-difference metric $((v_a - v_b) / (v_a + v_b))^2$.
    Ratio,
}

/// Result returned by [`krippendorff_alpha`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KrippendorffAlphaResult {
    /// Krippendorff's reliability coefficient $\alpha = 1 - D_o / D_e$.
    pub alpha: f64,
    /// Observed disagreement $D_o$.
    pub observed_disagreement: f64,
    /// Expected disagreement $D_e$.
    pub expected_disagreement: f64,
    /// Number of pairable units ($m_u \ge 2$ non-missing ratings).
    pub n_pairable_units: usize,
    /// Total number of pairable ratings $N = \sum m_u$.
    pub n_pairable_values: usize,
    /// Measurement scale used.
    pub scale: KrippendorffScale,
}

/// Krippendorff's $\alpha$ inter-rater reliability supporting missing ratings (`NaN`)
/// across all four measurement scales (`Nominal`, `Ordinal`, `Interval`, `Ratio`).
///
/// `data` is a `coders x units` matrix (`nrows >= 2, ncols >= 1`) where `NaN` encodes a
/// missing rating (`±Inf` is rejected with [`SoError::NonFiniteInput`]).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows < 2`, `ncols == 0`, or no
/// pairable unit ($m_u \ge 2$) exists; [`SoError::NonFiniteInput`] on `±Inf`; or
/// [`SoError::InvalidInput`] if `scale == Ratio` and negative ratings appear.
pub fn krippendorff_alpha(
    data: MatRef<'_, f64>,
    scale: KrippendorffScale,
) -> SoResult<KrippendorffAlphaResult> {
    let n_coders = data.nrows();
    let n_units = data.ncols();
    if n_coders < 2 {
        return Err(SoError::InsufficientObservations {
            context: "krippendorff_alpha coders".to_owned(),
            required: 2,
            actual: n_coders,
        });
    }
    if n_units == 0 {
        return Err(SoError::InsufficientObservations {
            context: "krippendorff_alpha units".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Collect finite non-NaN ratings per unit.
    let mut unit_vals: Vec<Vec<f64>> = Vec::with_capacity(n_units);
    let mut unique_bits: BTreeMap<u64, f64> = BTreeMap::new();
    for u in 0..n_units {
        let mut vals = Vec::new();
        for c in 0..n_coders {
            let v = data[(c, u)];
            if v.is_infinite() {
                return Err(SoError::NonFiniteInput {
                    name: "data".to_owned(),
                    index: c * n_units + u,
                });
            }
            if !v.is_nan() {
                let canon = if v == 0.0 { 0.0 } else { v };
                vals.push(canon);
            }
        }
        if vals.len() >= 2 {
            for &v in &vals {
                unique_bits.insert(v.to_bits(), v);
            }
            unit_vals.push(vals);
        }
    }

    if unit_vals.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "krippendorff_alpha pairable units".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let mut levels: Vec<f64> = unique_bits.into_values().collect();
    levels.sort_by(f64::total_cmp);
    if matches!(scale, KrippendorffScale::Ratio) && levels[0] < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "krippendorff_alpha (Ratio) requires non-negative ratings, got {}",
            levels[0]
        )));
    }

    let n_levels = levels.len();
    let mut level_idx: BTreeMap<u64, usize> = BTreeMap::new();
    for (idx, &v) in levels.iter().enumerate() {
        level_idx.insert(v.to_bits(), idx);
    }

    let mut coinc = vec![0.0_f64; n_levels * n_levels];
    let mut total_pairable = 0usize;
    let mut unit_counts = vec![0usize; n_levels];
    let mut active_levels = Vec::new();

    for vals in &unit_vals {
        let mu = vals.len();
        total_pairable += mu;
        active_levels.clear();
        for &v in vals {
            if let Some(&idx) = level_idx.get(&v.to_bits()) {
                if unit_counts[idx] == 0 {
                    active_levels.push(idx);
                }
                unit_counts[idx] += 1;
            }
        }
        let inv_m1 = 1.0 / ((mu - 1) as f64);
        for &a in &active_levels {
            let ca = unit_counts[a] as f64;
            coinc[a * n_levels + a] += ca * (ca - 1.0) * inv_m1;
            for &b in &active_levels {
                if a != b {
                    let cb = unit_counts[b] as f64;
                    coinc[a * n_levels + b] += ca * cb * inv_m1;
                }
            }
        }
        for &a in &active_levels {
            unit_counts[a] = 0;
        }
    }

    let mut marginals = vec![0.0_f64; n_levels];
    let mut n_tot_sum = NeumaierSum::new();
    for a in 0..n_levels {
        let mut s = NeumaierSum::new();
        for b in 0..n_levels {
            s.add(coinc[a * n_levels + b]);
        }
        marginals[a] = s.sum();
        n_tot_sum.add(marginals[a]);
    }
    let n_f = n_tot_sum.sum();

    // Prefix sums of marginals for O(1) Ordinal metric evaluation.
    let mut cum_n = vec![0.0_f64; n_levels + 1];
    for (a, &m_a) in marginals.iter().enumerate() {
        cum_n[a + 1] = cum_n[a] + m_a;
    }

    let delta_sq = |a: usize, b: usize| -> f64 {
        if a == b {
            return 0.0;
        }
        match scale {
            KrippendorffScale::Nominal => 1.0,
            KrippendorffScale::Ordinal => {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                let g = (cum_n[hi + 1] - cum_n[lo]) - 0.5 * (marginals[a] + marginals[b]);
                g * g
            }
            KrippendorffScale::Interval => {
                let d = levels[a] - levels[b];
                d * d
            }
            KrippendorffScale::Ratio => {
                let s = levels[a] + levels[b];
                if s == 0.0 {
                    0.0
                } else {
                    let r = (levels[a] - levels[b]) / s;
                    r * r
                }
            }
        }
    };

    let mut do_num = NeumaierSum::new();
    let mut de_num = NeumaierSum::new();
    for a in 0..n_levels {
        for b in (a + 1)..n_levels {
            let d2 = delta_sq(a, b);
            do_num.add(2.0 * coinc[a * n_levels + b] * d2);
            de_num.add(2.0 * marginals[a] * marginals[b] * d2);
        }
    }

    let d_o = do_num.sum() / n_f;
    let d_e = de_num.sum() / (n_f * (n_f - 1.0));
    let alpha_val = if d_e <= 0.0 { 1.0 } else { 1.0 - d_o / d_e };

    Ok(KrippendorffAlphaResult {
        alpha: alpha_val,
        observed_disagreement: d_o,
        expected_disagreement: d_e,
        n_pairable_units: unit_vals.len(),
        n_pairable_values: total_pairable,
        scale,
    })
}

// ============================================================================
// 6. Repeated-Measures One-Way ANOVA (Mauchly + GG / HF)
// ============================================================================

/// Result returned by [`rm_anova`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RmAnovaResult {
    /// Within-subject $F$-statistic $\mathrm{MS}_{\text{trt}} / \mathrm{MS}_{\text{err}}$.
    pub f_stat: f64,
    /// Uncorrected numerator degrees of freedom $k - 1$.
    pub df_num: f64,
    /// Uncorrected denominator degrees of freedom $(n - 1)(k - 1)$.
    pub df_den: f64,
    /// Uncorrected sphericity-assumed $p$-value.
    pub p_value: f64,
    /// Partial eta-squared $\eta_p^2 = \mathrm{SS}_{\text{trt}} / (\mathrm{SS}_{\text{trt}} + \mathrm{SS}_{\text{err}})$.
    pub partial_eta_sq: f64,
    /// Treatment sum of squares.
    pub ss_treatment: f64,
    /// Subject sum of squares.
    pub ss_subject: f64,
    /// Residual (subject $\times$ treatment) sum of squares.
    pub ss_error: f64,
    /// Treatment mean square.
    pub ms_treatment: f64,
    /// Residual mean square.
    pub ms_error: f64,
    /// Mauchly's sphericity $W$ (`None` when $k = 2$).
    pub mauchly_w: Option<f64>,
    /// Bartlett-adjusted Mauchly $\chi^2$ statistic (`None` when $k = 2$ or $n \le 2$).
    pub mauchly_chi2: Option<f64>,
    /// Mauchly $\chi^2$ degrees of freedom $d(d+1)/2 - 1$ (`None` when $k = 2$).
    pub mauchly_df: Option<f64>,
    /// Mauchly sphericity test $p$-value (`None` when $k = 2$ or $n \le 2$).
    pub mauchly_p_value: Option<f64>,
    /// Greenhouse–Geisser $\hat{\varepsilon}_{\text{GG}} \in \[1/(k-1), 1\]$.
    pub epsilon_gg: f64,
    /// Greenhouse–Geisser corrected $p$-value.
    pub p_value_gg: f64,
    /// Huynh–Feldt $\hat{\varepsilon}_{\text{HF}} \in \[1/(k-1), 1\]$.
    pub epsilon_hf: f64,
    /// Huynh–Feldt corrected $p$-value.
    pub p_value_hf: f64,
    /// Number of subjects $n$.
    pub n_subjects: usize,
    /// Number of repeated conditions $k$.
    pub n_conditions: usize,
}

/// Repeated-measures one-way ANOVA on an $n \times k$ subject-by-condition matrix (`n >= 2, k >= 2`)
/// with Mauchly's test of sphericity and Greenhouse–Geisser / Huynh–Feldt $\varepsilon$ corrections.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `nrows < 2` or `ncols < 2`, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn rm_anova(data: MatRef<'_, f64>) -> SoResult<RmAnovaResult> {
    let n = data.nrows();
    let k = data.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "rm_anova subjects".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "rm_anova conditions".to_owned(),
            required: 2,
            actual: k,
        });
    }
    validate_finite_mat("data", data)?;

    let nf = n as f64;
    let kf = k as f64;
    let d = k - 1;
    let df = d as f64;

    let mut subj_means = vec![0.0_f64; n];
    let mut cond_means = vec![0.0_f64; k];
    let mut grand_sum = NeumaierSum::new();
    for i in 0..n {
        let mut r_sum = NeumaierSum::new();
        for j in 0..k {
            let v = data[(i, j)];
            r_sum.add(v);
            cond_means[j] += v;
            grand_sum.add(v);
        }
        subj_means[i] = r_sum.sum() / kf;
    }
    for cm in &mut cond_means {
        *cm /= nf;
    }
    let grand_mean = grand_sum.sum() / (nf * kf);

    let mut ss_subj = NeumaierSum::new();
    for &sm in &subj_means {
        let diff = sm - grand_mean;
        ss_subj.add(kf * diff * diff);
    }
    let mut ss_trt = NeumaierSum::new();
    for &cm in &cond_means {
        let diff = cm - grand_mean;
        ss_trt.add(nf * diff * diff);
    }
    let mut ss_err = NeumaierSum::new();
    for i in 0..n {
        for j in 0..k {
            let resid = data[(i, j)] - subj_means[i] - cond_means[j] + grand_mean;
            ss_err.add(resid * resid);
        }
    }

    let ss_subject = ss_subj.sum();
    let ss_treatment = ss_trt.sum();
    let ss_error = ss_err.sum();
    let df_num = df;
    let df_den = (nf - 1.0) * df;
    let ms_treatment = ss_treatment / df_num;
    let ms_error = ss_error / df_den;

    let (f_stat, p_value) = if ms_error <= 0.0 {
        if ms_treatment <= 0.0 {
            (0.0, 1.0)
        } else {
            (f64::INFINITY, 0.0)
        }
    } else {
        let f = ms_treatment / ms_error;
        let p = FisherF::new(df_num, df_den)?.sf(f).clamp(0.0, 1.0);
        (f, p)
    };

    let partial_eta_sq = if ss_treatment + ss_error > 0.0 {
        ss_treatment / (ss_treatment + ss_error)
    } else {
        0.0
    };

    if k == 2 {
        return Ok(RmAnovaResult {
            f_stat,
            df_num,
            df_den,
            p_value,
            partial_eta_sq,
            ss_treatment,
            ss_subject,
            ss_error,
            ms_treatment,
            ms_error,
            mauchly_w: None,
            mauchly_chi2: None,
            mauchly_df: None,
            mauchly_p_value: None,
            epsilon_gg: 1.0,
            p_value_gg: p_value,
            epsilon_hf: 1.0,
            p_value_hf: p_value,
            n_subjects: n,
            n_conditions: k,
        });
    }

    // Build k x (k-1) orthonormal Helmert contrast matrix C.
    let mut c_mat = Mat::<f64>::zeros(k, d);
    for col in 0..d {
        let m = (col + 1) as f64;
        let norm = (m * (m + 1.0)).sqrt();
        for row in 0..=col {
            c_mat[(row, col)] = 1.0 / norm;
        }
        c_mat[(col + 1, col)] = -m / norm;
    }

    // Sample covariance S (k x k, ddof = 1) and contrast covariance Sigma_C = C^T S C.
    let mut s_cov = Mat::<f64>::zeros(k, k);
    for a in 0..k {
        for b in a..k {
            let mut acc = NeumaierSum::new();
            for i in 0..n {
                acc.add((data[(i, a)] - cond_means[a]) * (data[(i, b)] - cond_means[b]));
            }
            let val = acc.sum() / (nf - 1.0);
            s_cov[(a, b)] = val;
            s_cov[(b, a)] = val;
        }
    }
    let sc = mat_mul(s_cov.as_ref(), c_mat.as_ref())?;
    let mut sigma_c = mat_mul(c_mat.as_ref().transpose(), sc.as_ref())?;
    symmetrize(&mut sigma_c)?;

    let raw_eigs = SymEigSolver::eigenvalues_only(sigma_c.as_ref())?;
    let eigs: Vec<f64> = raw_eigs.iter().map(|&lam| lam.max(0.0)).collect();
    let sum_l: f64 = eigs.iter().sum();
    let sum_l2: f64 = eigs.iter().map(|&lam| lam * lam).sum();

    let min_eps = 1.0 / df;
    let eps_gg = if sum_l2 > 0.0 {
        ((sum_l * sum_l) / (df * sum_l2)).clamp(min_eps, 1.0)
    } else {
        1.0
    };

    // Huynh–Feldt with strict <= 0.0 => 1.0 denominator guard (when n <= k).
    let hf_den = df * ((nf - 1.0) - df * eps_gg);
    let eps_hf = if hf_den <= 0.0 {
        1.0
    } else {
        ((nf * df * eps_gg - 2.0) / hf_den).clamp(min_eps, 1.0)
    };

    let mauchly_df_val = (d * (d + 1) / 2 - 1) as f64;
    let mean_l = sum_l / df;
    let (mauchly_w, mauchly_chi2, mauchly_p_value) =
        if mean_l > 0.0 && eigs.iter().all(|&l| l > 0.0) {
            let log_w: f64 = eigs.iter().map(|&l| l.ln()).sum::<f64>() - df * mean_l.ln();
            let w = log_w.exp().clamp(0.0, 1.0);
            let bartlett = 1.0 - (2.0 * df * df + df + 2.0) / (6.0 * df * (nf - 1.0));
            if n > 2 && bartlett > 0.0 {
                let chi2 = (-(nf - 1.0) * bartlett * log_w).max(0.0);
                let p_m = ChiSquared::new(mauchly_df_val)?.sf(chi2).clamp(0.0, 1.0);
                (Some(w), Some(chi2), Some(p_m))
            } else {
                (Some(w), None, None)
            }
        } else {
            (Some(0.0), None, None)
        };

    let p_value_gg = if f_stat.is_finite() {
        FisherF::new(eps_gg * df_num, eps_gg * df_den)?
            .sf(f_stat)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let p_value_hf = if f_stat.is_finite() {
        FisherF::new(eps_hf * df_num, eps_hf * df_den)?
            .sf(f_stat)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(RmAnovaResult {
        f_stat,
        df_num,
        df_den,
        p_value,
        partial_eta_sq,
        ss_treatment,
        ss_subject,
        ss_error,
        ms_treatment,
        ms_error,
        mauchly_w,
        mauchly_chi2,
        mauchly_df: Some(mauchly_df_val),
        mauchly_p_value,
        epsilon_gg: eps_gg,
        p_value_gg,
        epsilon_hf: eps_hf,
        p_value_hf,
        n_subjects: n,
        n_conditions: k,
    })
}

// ============================================================================
// 7. Oaxaca–Blinder Decomposition (Zero so-reg Dependency, Jann 2008 SEs)
// ============================================================================

/// Reference coefficient weighting rule for two-fold Oaxaca–Blinder decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OaxacaReference {
    /// Use Group A coefficients $\hat{\beta}^* = \hat{\beta}_A$.
    GroupA,
    /// Use Group B coefficients $\hat{\beta}^* = \hat{\beta}_B$.
    GroupB,
    /// Reimers (1983) equal average $\hat{\beta}^* = 0.5 \hat{\beta}_A + 0.5 \hat{\beta}_B$.
    Reimers,
    /// Cotton (1988) sample-share weighted average $\hat{\beta}^* = \frac{n_A}{N}\hat{\beta}_A + \frac{n_B}{N}\hat{\beta}_B$.
    Cotton,
    /// Jann (2008) pooled OLS including group indicator $Y = X \beta^* + \delta D + \varepsilon$.
    #[default]
    NeumarkPooled,
}

/// Oaxaca–Blinder decomposition structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "fold", content = "reference", rename_all = "snake_case")]
pub enum OaxacaFold {
    /// Two-fold decomposition $\Delta \bar{Y} = E + U$.
    TwoFold(OaxacaReference),
    /// Three-fold decomposition $\Delta \bar{Y} = E + C + I$.
    ThreeFold,
}

/// Within-group OLS covariance estimator for [`oaxaca_blinder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OaxacaVcov {
    /// Classical homoskedastic OLS covariance $\hat{\sigma}^2 (X^\top X)^{-1}$.
    Homoskedastic,
    /// MacKinnon–White HC1 heteroskedasticity-consistent sandwich covariance (default).
    #[default]
    Hc1,
}

/// Single scalar estimate + Jann (2008) stochastic-regressor analytical SE and CI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OaxacaComponent {
    /// Point estimate.
    pub estimate: f64,
    /// Jann (2008) analytical standard error.
    pub std_error: f64,
    /// Asymptotic normal $z$-statistic.
    pub z_stat: f64,
    /// Two-sided normal $p$-value.
    pub p_value: f64,
    /// Two-sided $(1 - \alpha)$ confidence interval.
    pub conf_int: ConfInt,
}

/// Complete Oaxaca–Blinder decomposition result returned by [`oaxaca_blinder`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OaxacaResult {
    /// Sample mean of Group A outcome $\bar{Y}_A$.
    pub mean_a: f64,
    /// Sample mean of Group B outcome $\bar{Y}_B$.
    pub mean_b: f64,
    /// Raw mean outcome gap $\bar{Y}_A - \bar{Y}_B$.
    pub total_gap: f64,
    /// Analytical SE of the raw mean gap.
    pub gap_se: f64,
    /// Explained / endowments component $E$.
    pub explained: OaxacaComponent,
    /// Unexplained component ($C$ in 3-fold, $U$ in 2-fold).
    pub unexplained: OaxacaComponent,
    /// Interaction component $I$ (`Some` in 3-fold, `None` in 2-fold).
    pub interaction: Option<OaxacaComponent>,
    /// Coordinate-wise explained contributions (index 0 = intercept, 1..=p = covariates).
    pub detailed_explained: Vec<OaxacaComponent>,
    /// Coordinate-wise unexplained contributions.
    pub detailed_unexplained: Vec<OaxacaComponent>,
    /// Coordinate-wise interaction contributions (`Some` in 3-fold).
    pub detailed_interaction: Option<Vec<OaxacaComponent>>,
    /// Fitted OLS coefficients for Group A (intercept first).
    pub beta_a: Vec<f64>,
    /// Fitted OLS coefficients for Group B (intercept first).
    pub beta_b: Vec<f64>,
    /// Reference coefficient vector $\hat{\beta}^*$ (intercept first).
    pub beta_ref: Vec<f64>,
    /// Group A sample size $n_A$.
    pub n_a: usize,
    /// Group B sample size $n_B$.
    pub n_b: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

struct GroupOlsFit {
    beta: Vec<f64>,
    vcov: Mat<f64>,
    xtx_inv: Mat<f64>,
    resid: Vec<f64>,
    sigma2: f64,
    x_mean: Vec<f64>,
    x_mean_vcov: Mat<f64>,
}

fn fit_oaxaca_ols(x: MatRef<'_, f64>, y: &[f64], vcov_kind: OaxacaVcov) -> SoResult<GroupOlsFit> {
    let n = x.nrows();
    let p = x.ncols();
    let d = p + 1;
    if n <= d {
        return Err(SoError::InsufficientObservations {
            context: "oaxaca_blinder group OLS".to_owned(),
            required: d + 1,
            actual: n,
        });
    }
    let z = Mat::from_fn(n, d, |i, j| if j == 0 { 1.0 } else { x[(i, j - 1)] });
    let qr = ColPivQrSolver::factor_equilibrated(z.as_ref())?;
    if qr.rank() < d {
        return Err(SoError::SingularMatrix(
            "oaxaca_blinder: group design matrix is rank-deficient".to_owned(),
        ));
    }
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y))?.as_ref());
    let xtx_inv = qr.xtx_pinv()?;

    let mut resid = Vec::with_capacity(n);
    let mut rss = NeumaierSum::new();
    for i in 0..n {
        let mut pred = beta[0];
        for j in 0..p {
            pred += x[(i, j)] * beta[j + 1];
        }
        let e = y[i] - pred;
        resid.push(e);
        rss.add(e * e);
    }
    let nf = n as f64;
    let df = (n - d) as f64;
    let sigma2 = rss.sum() / df;

    let mut vcov = match vcov_kind {
        OaxacaVcov::Homoskedastic => Mat::from_fn(d, d, |i, j| sigma2 * xtx_inv[(i, j)]),
        OaxacaVcov::Hc1 => {
            let w: Vec<f64> = resid.iter().map(|&e| e * e).collect();
            let meat = gram_xtwx(z.as_ref(), &w)?;
            let tmp = mat_mul(xtx_inv.as_ref(), meat.as_ref())?;
            let raw = mat_mul(tmp.as_ref(), xtx_inv.as_ref())?;
            let scale = nf / df;
            Mat::from_fn(d, d, |i, j| scale * raw[(i, j)])
        }
    };
    symmetrize(&mut vcov)?;

    // Mean vector (index 0 = 1.0 with zero variance) and Cov(X_bar) = S_X / n.
    let mut x_mean = vec![0.0_f64; d];
    x_mean[0] = 1.0;
    for j in 0..p {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add(x[(i, j)]);
        }
        x_mean[j + 1] = s.sum() / nf;
    }

    let mut x_mean_vcov = Mat::<f64>::zeros(d, d);
    let denom = nf * (nf - 1.0);
    for a in 0..p {
        for b in a..p {
            let mut s = NeumaierSum::new();
            for i in 0..n {
                s.add((x[(i, a)] - x_mean[a + 1]) * (x[(i, b)] - x_mean[b + 1]));
            }
            let val = s.sum() / denom;
            x_mean_vcov[(a + 1, b + 1)] = val;
            x_mean_vcov[(b + 1, a + 1)] = val;
        }
    }
    symmetrize(&mut x_mean_vcov)?;

    Ok(GroupOlsFit {
        beta,
        vcov,
        xtx_inv,
        resid,
        sigma2,
        x_mean,
        x_mean_vcov,
    })
}

fn quad_vec_mat(v: &[f64], m: MatRef<'_, f64>) -> SoResult<f64> {
    let mv = mat_vec_mul(m, v)?;
    dot(v, &mv)
}

/// Exact Jann (2008, eq. 12–14) bilinear variance:
/// `a^T V_b a + b^T V_a b + tr(V_a V_b)`.
fn jann_bilinear_var(
    a: &[f64],
    va: MatRef<'_, f64>,
    b: &[f64],
    vb: MatRef<'_, f64>,
) -> SoResult<f64> {
    let t1 = quad_vec_mat(a, vb)?;
    let t2 = quad_vec_mat(b, va)?;
    let prod = mat_mul(va, vb)?;
    let t3 = trace(prod.as_ref())?;
    Ok((t1 + t2 + t3).max(0.0))
}

fn make_oaxaca_component(est: f64, var: f64, alpha: f64) -> SoResult<OaxacaComponent> {
    let se = var.max(0.0).sqrt();
    let z_crit = norm_isf(0.5 * alpha);
    let (z_stat, p_value) = if se > 0.0 {
        let z = est / se;
        (z, (2.0 * norm_sf(z.abs())).clamp(0.0, 1.0))
    } else if est == 0.0 {
        (0.0, 1.0)
    } else {
        (f64::INFINITY.copysign(est), 0.0)
    };
    let hw = z_crit * se;
    let conf_int = ConfInt::new(est - hw, est + hw, 1.0 - alpha)?;
    Ok(OaxacaComponent {
        estimate: est,
        std_error: se,
        z_stat,
        p_value,
        conf_int,
    })
}

/// Oaxaca–Blinder two-fold or three-fold mean-outcome decomposition with exact Jann (2008)
/// stochastic-regressor analytical standard errors (zero `so-reg` dependency).
///
/// An intercept is automatically prepended to `x_a` and `x_b`. In 3-fold mode,
/// `explained + unexplained + interaction == mean_a - mean_b`; in 2-fold mode,
/// `explained + unexplained == mean_a - mean_b`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] on mismatched row/column counts,
/// [`SoError::InsufficientObservations`] if either group has $\le p + 1$ rows,
/// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::SingularMatrix`] on
/// rank-deficient designs.
pub fn oaxaca_blinder(
    x_a: MatRef<'_, f64>,
    y_a: &[f64],
    x_b: MatRef<'_, f64>,
    y_b: &[f64],
    fold: OaxacaFold,
    vcov_kind: OaxacaVcov,
    alpha: f64,
) -> SoResult<OaxacaResult> {
    let na = x_a.nrows();
    let nb = x_b.nrows();
    let p = x_a.ncols();
    if x_b.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "oaxaca_blinder x_b ncols".to_owned(),
            expected: p,
            actual: x_b.ncols(),
        });
    }
    if y_a.len() != na {
        return Err(SoError::DimensionMismatch {
            context: "oaxaca_blinder y_a".to_owned(),
            expected: na,
            actual: y_a.len(),
        });
    }
    if y_b.len() != nb {
        return Err(SoError::DimensionMismatch {
            context: "oaxaca_blinder y_b".to_owned(),
            expected: nb,
            actual: y_b.len(),
        });
    }
    validate_finite_mat("x_a", x_a)?;
    validate_finite_slice("y_a", y_a)?;
    validate_finite_mat("x_b", x_b)?;
    validate_finite_slice("y_b", y_b)?;
    validate_alpha("alpha", alpha)?;

    let d = p + 1;
    let fit_a = fit_oaxaca_ols(x_a, y_a, vcov_kind)?;
    let fit_b = fit_oaxaca_ols(x_b, y_b, vcov_kind)?;

    let (mean_a, sse_ya) = mean_and_sse(y_a);
    let (mean_b, sse_yb) = mean_and_sse(y_b);
    let total_gap = mean_a - mean_b;
    let gap_var =
        sse_ya / ((na as f64) * ((na - 1) as f64)) + sse_yb / ((nb as f64) * ((nb - 1) as f64));
    let gap_se = gap_var.max(0.0).sqrt();

    let dx: Vec<f64> = (0..d).map(|j| fit_a.x_mean[j] - fit_b.x_mean[j]).collect();
    let db: Vec<f64> = (0..d).map(|j| fit_a.beta[j] - fit_b.beta[j]).collect();
    let mut v_dx = Mat::from_fn(d, d, |i, j| {
        fit_a.x_mean_vcov[(i, j)] + fit_b.x_mean_vcov[(i, j)]
    });
    symmetrize(&mut v_dx)?;
    let mut v_db = Mat::from_fn(d, d, |i, j| fit_a.vcov[(i, j)] + fit_b.vcov[(i, j)]);
    symmetrize(&mut v_db)?;

    match fold {
        OaxacaFold::ThreeFold => {
            let e_est = dot(&dx, &fit_b.beta)?;
            let c_est = dot(&fit_b.x_mean, &db)?;
            let i_est = dot(&dx, &db)?;

            let e_var = jann_bilinear_var(&dx, v_dx.as_ref(), &fit_b.beta, fit_b.vcov.as_ref())?;
            let c_var = jann_bilinear_var(
                &fit_b.x_mean,
                fit_b.x_mean_vcov.as_ref(),
                &db,
                v_db.as_ref(),
            )?;
            let i_var = jann_bilinear_var(&dx, v_dx.as_ref(), &db, v_db.as_ref())?;

            let mut det_e = Vec::with_capacity(d);
            let mut det_c = Vec::with_capacity(d);
            let mut det_i = Vec::with_capacity(d);
            for j in 0..d {
                let ve_j = dx[j] * dx[j] * fit_b.vcov[(j, j)]
                    + fit_b.beta[j] * fit_b.beta[j] * v_dx[(j, j)]
                    + v_dx[(j, j)] * fit_b.vcov[(j, j)];
                let vc_j = fit_b.x_mean[j] * fit_b.x_mean[j] * v_db[(j, j)]
                    + db[j] * db[j] * fit_b.x_mean_vcov[(j, j)]
                    + fit_b.x_mean_vcov[(j, j)] * v_db[(j, j)];
                let vi_j = dx[j] * dx[j] * v_db[(j, j)]
                    + db[j] * db[j] * v_dx[(j, j)]
                    + v_dx[(j, j)] * v_db[(j, j)];
                det_e.push(make_oaxaca_component(dx[j] * fit_b.beta[j], ve_j, alpha)?);
                det_c.push(make_oaxaca_component(fit_b.x_mean[j] * db[j], vc_j, alpha)?);
                det_i.push(make_oaxaca_component(dx[j] * db[j], vi_j, alpha)?);
            }

            Ok(OaxacaResult {
                mean_a,
                mean_b,
                total_gap,
                gap_se,
                explained: make_oaxaca_component(e_est, e_var, alpha)?,
                unexplained: make_oaxaca_component(c_est, c_var, alpha)?,
                interaction: Some(make_oaxaca_component(i_est, i_var, alpha)?),
                detailed_explained: det_e,
                detailed_unexplained: det_c,
                detailed_interaction: Some(det_i),
                beta_a: fit_a.beta,
                beta_b: fit_b.beta.clone(),
                beta_ref: fit_b.beta,
                n_a: na,
                n_b: nb,
                alpha,
            })
        }
        OaxacaFold::TwoFold(ref_mode) => {
            if let Some(w) = match ref_mode {
                OaxacaReference::GroupA => Some(1.0_f64),
                OaxacaReference::GroupB => Some(0.0_f64),
                OaxacaReference::Reimers => Some(0.5_f64),
                OaxacaReference::Cotton => Some((na as f64) / ((na + nb) as f64)),
                OaxacaReference::NeumarkPooled => None,
            } {
                let ow = 1.0 - w;
                let beta_ref: Vec<f64> = (0..d)
                    .map(|j| w * fit_a.beta[j] + ow * fit_b.beta[j])
                    .collect();
                let mut v_bref = Mat::from_fn(d, d, |i, j| {
                    w * w * fit_a.vcov[(i, j)] + ow * ow * fit_b.vcov[(i, j)]
                });
                symmetrize(&mut v_bref)?;

                // U = ((1 - w) X_bar_A + w X_bar_B)^T (beta_A - beta_B).
                let x_eff: Vec<f64> = (0..d)
                    .map(|j| ow * fit_a.x_mean[j] + w * fit_b.x_mean[j])
                    .collect();
                let mut v_xeff = Mat::from_fn(d, d, |i, j| {
                    ow * ow * fit_a.x_mean_vcov[(i, j)] + w * w * fit_b.x_mean_vcov[(i, j)]
                });
                symmetrize(&mut v_xeff)?;

                let e_est = dot(&dx, &beta_ref)?;
                let u_est = dot(&x_eff, &db)?;
                let e_var = jann_bilinear_var(&dx, v_dx.as_ref(), &beta_ref, v_bref.as_ref())?;
                let u_var = jann_bilinear_var(&x_eff, v_xeff.as_ref(), &db, v_db.as_ref())?;

                let mut det_e = Vec::with_capacity(d);
                let mut det_u = Vec::with_capacity(d);
                for j in 0..d {
                    let ve_j = dx[j] * dx[j] * v_bref[(j, j)]
                        + beta_ref[j] * beta_ref[j] * v_dx[(j, j)]
                        + v_dx[(j, j)] * v_bref[(j, j)];
                    let vu_j = x_eff[j] * x_eff[j] * v_db[(j, j)]
                        + db[j] * db[j] * v_xeff[(j, j)]
                        + v_xeff[(j, j)] * v_db[(j, j)];
                    det_e.push(make_oaxaca_component(dx[j] * beta_ref[j], ve_j, alpha)?);
                    det_u.push(make_oaxaca_component(x_eff[j] * db[j], vu_j, alpha)?);
                }

                Ok(OaxacaResult {
                    mean_a,
                    mean_b,
                    total_gap,
                    gap_se,
                    explained: make_oaxaca_component(e_est, e_var, alpha)?,
                    unexplained: make_oaxaca_component(u_est, u_var, alpha)?,
                    interaction: None,
                    detailed_explained: det_e,
                    detailed_unexplained: det_u,
                    detailed_interaction: None,
                    beta_a: fit_a.beta,
                    beta_b: fit_b.beta,
                    beta_ref,
                    n_a: na,
                    n_b: nb,
                    alpha,
                })
            } else {
                // Jann (2008) pooled OLS including group indicator D = 1{group == A}.
                let n_tot = na + nb;
                let dp = d + 1;
                let mut z_pool = Mat::<f64>::zeros(n_tot, dp);
                let mut y_pool = Vec::with_capacity(n_tot);
                for i in 0..na {
                    z_pool[(i, 0)] = 1.0;
                    for j in 0..p {
                        z_pool[(i, j + 1)] = x_a[(i, j)];
                    }
                    z_pool[(i, d)] = 1.0;
                    y_pool.push(y_a[i]);
                }
                for i in 0..nb {
                    let row = na + i;
                    z_pool[(row, 0)] = 1.0;
                    for j in 0..p {
                        z_pool[(row, j + 1)] = x_b[(i, j)];
                    }
                    z_pool[(row, d)] = 0.0;
                    y_pool.push(y_b[i]);
                }

                let qr_p = ColPivQrSolver::factor_equilibrated(z_pool.as_ref())?;
                if qr_p.rank() < dp {
                    return Err(SoError::SingularMatrix(
                        "oaxaca_blinder: pooled Neumark design matrix is rank-deficient".to_owned(),
                    ));
                }
                let gamma_p = col_to_vec(qr_p.solve_ls(col_ref_from_slice(&y_pool))?.as_ref());
                let beta_ref: Vec<f64> = gamma_p[..d].to_vec();
                let ztz_inv = qr_p.xtx_pinv()?;

                let mut resid_p = Vec::with_capacity(n_tot);
                let mut rss_p = NeumaierSum::new();
                for i in 0..n_tot {
                    let mut pred = 0.0_f64;
                    for c in 0..dp {
                        pred += z_pool[(i, c)] * gamma_p[c];
                    }
                    let e = y_pool[i] - pred;
                    resid_p.push(e);
                    rss_p.add(e * e);
                }
                let df_p = (n_tot - dp) as f64;
                let sigma2_p = rss_p.sum() / df_p;

                let vcov_p_full = match vcov_kind {
                    OaxacaVcov::Homoskedastic => {
                        Mat::from_fn(dp, dp, |i, j| sigma2_p * ztz_inv[(i, j)])
                    }
                    OaxacaVcov::Hc1 => {
                        let w: Vec<f64> = resid_p.iter().map(|&e| e * e).collect();
                        let meat = gram_xtwx(z_pool.as_ref(), &w)?;
                        let tmp = mat_mul(ztz_inv.as_ref(), meat.as_ref())?;
                        let raw = mat_mul(tmp.as_ref(), ztz_inv.as_ref())?;
                        let scale = (n_tot as f64) / df_p;
                        Mat::from_fn(dp, dp, |i, j| scale * raw[(i, j)])
                    }
                };
                let mut v_bref = Mat::from_fn(d, d, |i, j| vcov_p_full[(i, j)]);
                symmetrize(&mut v_bref)?;

                // Cross-covariances Cov(beta_A, beta^*) and Cov(beta_B, beta^*) via score inner products.
                let ztz_inv_top = Mat::from_fn(d, dp, |i, j| ztz_inv[(i, j)]);
                let mut cov_a_ref = Mat::<f64>::zeros(d, d);
                let mut cov_b_ref = Mat::<f64>::zeros(d, d);

                let z_a_mat =
                    Mat::from_fn(na, d, |i, j| if j == 0 { 1.0 } else { x_a[(i, j - 1)] });
                let z_b_mat =
                    Mat::from_fn(nb, d, |i, j| if j == 0 { 1.0 } else { x_b[(i, j - 1)] });
                let zp_a = Mat::from_fn(na, dp, |i, j| z_pool[(i, j)]);
                let zp_b = Mat::from_fn(nb, dp, |i, j| z_pool[(na + i, j)]);

                match vcov_kind {
                    OaxacaVcov::Homoskedastic => {
                        let xza = mat_mul(z_a_mat.as_ref().transpose(), zp_a.as_ref())?;
                        let t1 = mat_mul(fit_a.xtx_inv.as_ref(), xza.as_ref())?;
                        let raw_a = mat_mul_t(t1.as_ref(), ztz_inv_top.as_ref())?;
                        for i in 0..d {
                            for j in 0..d {
                                cov_a_ref[(i, j)] = fit_a.sigma2 * raw_a[(i, j)];
                            }
                        }

                        let xzb = mat_mul(z_b_mat.as_ref().transpose(), zp_b.as_ref())?;
                        let t2 = mat_mul(fit_b.xtx_inv.as_ref(), xzb.as_ref())?;
                        let raw_b = mat_mul_t(t2.as_ref(), ztz_inv_top.as_ref())?;
                        for i in 0..d {
                            for j in 0..d {
                                cov_b_ref[(i, j)] = fit_b.sigma2 * raw_b[(i, j)];
                            }
                        }
                    }
                    OaxacaVcov::Hc1 => {
                        let sa = ((na as f64) / ((na - d) as f64) * (n_tot as f64) / df_p).sqrt();
                        let sb = ((nb as f64) / ((nb - d) as f64) * (n_tot as f64) / df_p).sqrt();
                        let mut meat_a = Mat::<f64>::zeros(d, dp);
                        for i in 0..na {
                            let w = fit_a.resid[i] * resid_p[i];
                            for r in 0..d {
                                let zr = z_a_mat[(i, r)] * w;
                                for c in 0..dp {
                                    meat_a[(r, c)] += zr * zp_a[(i, c)];
                                }
                            }
                        }
                        let t1 = mat_mul(fit_a.xtx_inv.as_ref(), meat_a.as_ref())?;
                        let raw_a = mat_mul_t(t1.as_ref(), ztz_inv_top.as_ref())?;
                        for i in 0..d {
                            for j in 0..d {
                                cov_a_ref[(i, j)] = sa * raw_a[(i, j)];
                            }
                        }

                        let mut meat_b = Mat::<f64>::zeros(d, dp);
                        for i in 0..nb {
                            let w = fit_b.resid[i] * resid_p[na + i];
                            for r in 0..d {
                                let zr = z_b_mat[(i, r)] * w;
                                for c in 0..dp {
                                    meat_b[(r, c)] += zr * zp_b[(i, c)];
                                }
                            }
                        }
                        let t2 = mat_mul(fit_b.xtx_inv.as_ref(), meat_b.as_ref())?;
                        let raw_b = mat_mul_t(t2.as_ref(), ztz_inv_top.as_ref())?;
                        for i in 0..d {
                            for j in 0..d {
                                cov_b_ref[(i, j)] = sb * raw_b[(i, j)];
                            }
                        }
                    }
                }

                let d_a: Vec<f64> = (0..d).map(|j| fit_a.beta[j] - beta_ref[j]).collect();
                let d_b: Vec<f64> = (0..d).map(|j| beta_ref[j] - fit_b.beta[j]).collect();
                let mut v_da = Mat::from_fn(d, d, |i, j| {
                    fit_a.vcov[(i, j)] + v_bref[(i, j)] - cov_a_ref[(i, j)] - cov_a_ref[(j, i)]
                });
                symmetrize(&mut v_da)?;
                let mut v_db_p = Mat::from_fn(d, d, |i, j| {
                    fit_b.vcov[(i, j)] + v_bref[(i, j)] - cov_b_ref[(i, j)] - cov_b_ref[(j, i)]
                });
                symmetrize(&mut v_db_p)?;
                let cov_da_db = Mat::from_fn(d, d, |i, j| {
                    cov_a_ref[(i, j)] - v_bref[(i, j)] + cov_b_ref[(j, i)]
                });

                let e_est = dot(&dx, &beta_ref)?;
                let u_est = dot(&fit_a.x_mean, &d_a)? + dot(&fit_b.x_mean, &d_b)?;
                let e_var = jann_bilinear_var(&dx, v_dx.as_ref(), &beta_ref, v_bref.as_ref())?;

                let u_var_a = jann_bilinear_var(
                    &fit_a.x_mean,
                    fit_a.x_mean_vcov.as_ref(),
                    &d_a,
                    v_da.as_ref(),
                )?;
                let u_var_b = jann_bilinear_var(
                    &fit_b.x_mean,
                    fit_b.x_mean_vcov.as_ref(),
                    &d_b,
                    v_db_p.as_ref(),
                )?;
                let cross_vec = mat_vec_mul(cov_da_db.as_ref(), &fit_b.x_mean)?;
                let u_cross = 2.0 * dot(&fit_a.x_mean, &cross_vec)?;
                let u_var = (u_var_a + u_var_b + u_cross).max(0.0);

                let mut det_e = Vec::with_capacity(d);
                let mut det_u = Vec::with_capacity(d);
                for j in 0..d {
                    let ve_j = dx[j] * dx[j] * v_bref[(j, j)]
                        + beta_ref[j] * beta_ref[j] * v_dx[(j, j)]
                        + v_dx[(j, j)] * v_bref[(j, j)];
                    let u_j = fit_a.x_mean[j] * d_a[j] + fit_b.x_mean[j] * d_b[j];
                    let vu_j = (fit_a.x_mean[j] * fit_a.x_mean[j] * v_da[(j, j)]
                        + d_a[j] * d_a[j] * fit_a.x_mean_vcov[(j, j)]
                        + fit_a.x_mean_vcov[(j, j)] * v_da[(j, j)]
                        + fit_b.x_mean[j] * fit_b.x_mean[j] * v_db_p[(j, j)]
                        + d_b[j] * d_b[j] * fit_b.x_mean_vcov[(j, j)]
                        + fit_b.x_mean_vcov[(j, j)] * v_db_p[(j, j)]
                        + 2.0 * fit_a.x_mean[j] * fit_b.x_mean[j] * cov_da_db[(j, j)])
                        .max(0.0);
                    det_e.push(make_oaxaca_component(dx[j] * beta_ref[j], ve_j, alpha)?);
                    det_u.push(make_oaxaca_component(u_j, vu_j, alpha)?);
                }

                Ok(OaxacaResult {
                    mean_a,
                    mean_b,
                    total_gap,
                    gap_se,
                    explained: make_oaxaca_component(e_est, e_var, alpha)?,
                    unexplained: make_oaxaca_component(u_est, u_var, alpha)?,
                    interaction: None,
                    detailed_explained: det_e,
                    detailed_unexplained: det_u,
                    detailed_interaction: None,
                    beta_a: fit_a.beta,
                    beta_b: fit_b.beta,
                    beta_ref,
                    n_a: na,
                    n_b: nb,
                    alpha,
                })
            }
        }
    }
}

// ============================================================================
// 8. Circular / Directional Statistics
// ============================================================================

fn circular_cs(angles: &[f64]) -> (f64, f64) {
    let mut c = NeumaierSum::new();
    let mut s = NeumaierSum::new();
    for &theta in angles {
        let (st, ct) = theta.sin_cos();
        c.add(ct);
        s.add(st);
    }
    (c.sum(), s.sum())
}

/// Circular sample mean angle in `\[0, 2\pi)` (radians).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `angles` is empty, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn circular_mean(angles: &[f64]) -> SoResult<f64> {
    validate_non_empty_finite("angles", angles)?;
    let (c, s) = circular_cs(angles);
    if c == 0.0 && s == 0.0 {
        return Ok(0.0);
    }
    Ok(s.atan2(c).rem_euclid(TAU))
}

/// Mean resultant length $\bar{R} = \frac{1}{n}\sqrt{(\sum \cos \theta_i)^2 + (\sum \sin \theta_i)^2} \in \[0, 1\]$.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `angles` is empty, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn circular_resultant_length(angles: &[f64]) -> SoResult<f64> {
    validate_non_empty_finite("angles", angles)?;
    let (c, s) = circular_cs(angles);
    Ok((c.hypot(s) / (angles.len() as f64)).clamp(0.0, 1.0))
}

/// Rayleigh's test of uniformity on the circle ($H_0$: uniform on `\[0, 2\pi)` vs unimodal
/// departure) using Wilkie's (1983) finite-sample expansion with positive-tail guard.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `angles.len() < 2`, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn rayleigh_test(angles: &[f64]) -> SoResult<HypothesisTest> {
    validate_min_len_finite("rayleigh_test", "angles", angles, 2)?;
    let n = angles.len() as f64;
    let (c, s) = circular_cs(angles);
    let r_bar = (c.hypot(s) / n).clamp(0.0, 1.0);
    let z = n * r_bar * r_bar;
    let exp_neg_z = (-z).exp();
    let poly = 1.0 + (2.0 * z - z * z) / (4.0 * n)
        - (24.0 * z - 132.0 * z * z + 76.0 * z * z * z - 9.0 * z * z * z * z) / (288.0 * n * n);
    let p_raw = exp_neg_z * poly;
    let p_value = if !p_raw.is_finite() || p_raw <= 0.0 {
        exp_neg_z
    } else {
        p_raw
    }
    .clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Rayleigh test of circular uniformity".to_owned(),
        statistic: z,
        p_value,
        df: None,
        alternative: Alternative::Greater,
        estimate: Some(r_bar),
        null_value: Some(0.0),
        conf_int: None,
    })
}

/// Estimate von Mises concentration $\hat{\kappa}$ solving $I_{1e}(\kappa) / I_{0e}(\kappa) = \bar{R}$
/// via Best–Fisher initialization + Newton–Raphson polishing.
fn estimate_von_mises_kappa(r_bar: f64) -> f64 {
    let r = r_bar.clamp(1e-12, 1.0 - 1e-12);
    let mut kappa = if r < 0.53 {
        2.0 * r + r * r * r + (5.0 / 6.0) * r.powi(5)
    } else if r < 0.85 {
        -0.4 + 1.39 * r + 0.43 / (1.0 - r)
    } else {
        1.0 / (r * r * r - 4.0 * r * r + 3.0 * r)
    };
    kappa = kappa.max(1e-6);

    for _ in 0..25 {
        let a1 = bessel_i1e(kappa) / bessel_i0e(kappa);
        let diff = a1 - r;
        if diff.abs() <= 1e-13 {
            break;
        }
        let deriv = 1.0 - a1 * a1 - a1 / kappa;
        if !deriv.is_finite() || deriv <= 1e-15 {
            break;
        }
        let next = (kappa - diff / deriv).max(1e-8);
        if (next - kappa).abs() <= 1e-13 * kappa.max(1.0) {
            kappa = next;
            break;
        }
        kappa = next;
    }
    kappa
}

/// Watson–Williams (1956) multi-sample $F$-test for equal mean directions across $k \ge 2$
/// circular samples (in radians), using exact Newton–Raphson $\hat{\kappa}$ via scaled
/// Bessel functions [`bessel_i0e`]/[`bessel_i1e`] and Stephens' (1969) correction factor.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `groups.len() < 2`, any group is empty,
/// or total $N \le k$; [`SoError::NonFiniteInput`] on non-finite angles; or
/// [`SoError::InvalidInput`] if within-group dispersion is identically zero ($N == \sum R_g$).
pub fn watson_williams_test(groups: &[&[f64]]) -> SoResult<HypothesisTest> {
    let k = groups.len();
    if k < 2 {
        return Err(SoError::InsufficientObservations {
            context: "watson_williams_test groups".to_owned(),
            required: 2,
            actual: k,
        });
    }
    let mut n_tot = 0usize;
    let mut sum_rg = NeumaierSum::new();
    let mut c_tot = NeumaierSum::new();
    let mut s_tot = NeumaierSum::new();

    for (idx, grp) in groups.iter().enumerate() {
        validate_non_empty_finite(&format!("groups[{idx}]"), grp)?;
        n_tot += grp.len();
        let (cg, sg) = circular_cs(grp);
        sum_rg.add(cg.hypot(sg));
        c_tot.add(cg);
        s_tot.add(sg);
    }
    if n_tot <= k {
        return Err(SoError::InsufficientObservations {
            context: "watson_williams_test total observations".to_owned(),
            required: k + 1,
            actual: n_tot,
        });
    }

    let nf = n_tot as f64;
    let kf = k as f64;
    let sum_r = sum_rg.sum();
    let r_pooled = c_tot.sum().hypot(s_tot.sum());
    let denom = nf - sum_r;
    if denom <= 1e-14 {
        return Err(SoError::InvalidInput(
            "watson_williams_test: zero within-group angular dispersion".to_owned(),
        ));
    }

    let r_bar_w = (sum_r / nf).clamp(0.0, 1.0 - 1e-12);
    let kappa_hat = estimate_von_mises_kappa(r_bar_w);
    let stephens = 1.0 + 3.0 / (8.0 * kappa_hat);
    let df1 = kf - 1.0;
    let df2 = nf - kf;
    let f_stat = (stephens * (df2 / df1) * ((sum_r - r_pooled).max(0.0) / denom)).max(0.0);
    let p_value = FisherF::new(df1, df2)?.sf(f_stat).clamp(0.0, 1.0);

    Ok(HypothesisTest {
        test_name: "Watson-Williams circular F-test".to_owned(),
        statistic: f_stat,
        p_value,
        df: Some(df1),
        alternative: Alternative::Greater,
        estimate: Some(kappa_hat),
        null_value: Some(0.0),
        conf_int: None,
    })
}
