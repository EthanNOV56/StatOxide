//! Combinatorially Symmetric Cross-Validation (CSCV) for quantifying model-selection
//! overfitting across balanced temporal block partitions.
//!
//! Given a $T \times N$ matrix of sequential performance scores for $N \ge 2$ candidate
//! models (higher values represent better model performance; callers holding losses
//! $L_{t,n}$ pass $-L_{t,n}$), [`cscv_overfitting_test`] partitions the $T$ rows into
//! $S \ge 2$ even contiguous equal-length blocks, evaluates balanced half-splits
//! $(J, \bar{J})$ via complementary-pair decomposition, and estimates:
//!
//! - `p_overfit`: the probability that the in-sample argmax model performs below the
//!   out-of-sample median candidate (with exact mid-mass handling at rank ties and odd-$N$
//!   exact medians),
//! - the finite-bounded rank-logit distribution $\lambda_c = \ln(\bar{\omega}_c / (1 - \bar{\omega}_c))$,
//! - the in-sample versus out-of-sample performance degradation regression, and
//! - the out-of-sample threshold-underperformance rate.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{
    Mat, MatRef, accurate_mean, accurate_mean_and_residuals, pow2_exponent, scale_by_pow2_exp,
    sterbenz_anchor, validate_finite_mat,
};
use so_special::NeumaierSum;

/// Safety cap for unbounded exact enumeration when `max_combinations` is `None`.
const MAX_UNBOUNDED_COMBINATIONS: u128 = 1_000_000;

/// Maximum number of evaluated balanced splits permitted in a single call.
const MAX_EVALUATED_COMBINATIONS: usize = 10_000_000;

/// Half-sample model scoring functional for [`cscv_overfitting_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CscvMetric {
    /// Arithmetic sample mean `(1 / m) * sum_t x_t`.
    #[default]
    Mean,
    /// Studentized mean (location-to-scale t-ratio) `mean(x) / std(x, ddof)`.
    Studentized {
        /// Degrees-of-freedom adjustment in sample standard deviation (`m - ddof` denominator).
        ddof: usize,
    },
}

impl CscvMetric {
    /// Convenience constructor for `CscvMetric::Studentized { ddof: 1 }`.
    #[must_use]
    pub const fn studentized() -> Self {
        Self::Studentized { ddof: 1 }
    }
}

/// Configuration for [`cscv_overfitting_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CscvConfig {
    /// Even number of contiguous equal-length time blocks `S >= 2` (default `16`).
    pub n_blocks: usize,
    /// Built-in half-sample scoring metric (default `CscvMetric::Mean`).
    pub metric: CscvMetric,
    /// Maximum balanced splits `C` to evaluate (`None` => exact enumeration of all `C(S, S/2)` splits).
    pub max_combinations: Option<usize>,
    /// Out-of-sample score threshold `tau` for `prob_oos_below_threshold` (default `0.0`).
    pub oos_threshold: f64,
    /// Deterministic 64-bit seed used when `C(S, S/2) > max_combinations` (default `42`).
    pub seed: u64,
}

impl Default for CscvConfig {
    fn default() -> Self {
        Self {
            n_blocks: 16,
            metric: CscvMetric::Mean,
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        }
    }
}

/// Output of [`cscv_overfitting_test`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CscvResult {
    /// Estimated probability of model-selection overfitting in `[0.0, 1.0]`.
    pub p_overfit: f64,
    /// Sample mean of rank logits `lambda_c`.
    pub logit_mean: f64,
    /// Sample standard deviation (`ddof = 1`) of rank logits `lambda_c`.
    pub logit_std: f64,
    /// Sample median (Hyndman–Fan Type-7 `q50`) of rank logits.
    pub logit_median: f64,
    /// Hyndman–Fan Type-7 `0.05` quantile of rank logits.
    pub logit_q05: f64,
    /// Hyndman–Fan Type-7 `0.25` quantile of rank logits.
    pub logit_q25: f64,
    /// Hyndman–Fan Type-7 `0.75` quantile of rank logits.
    pub logit_q75: f64,
    /// Hyndman–Fan Type-7 `0.95` quantile of rank logits.
    pub logit_q95: f64,
    /// OLS slope `beta` of `R_OOS(n*_c) = alpha + beta * R_IS(n*_c)` (`0.0` if IS winner scores are constant).
    pub degradation_slope: f64,
    /// OLS intercept `alpha` of `R_OOS(n*_c) = alpha + beta * R_IS(n*_c)`.
    pub degradation_intercept: f64,
    /// Proportion of splits with `R_OOS(n*_c) < oos_threshold`.
    pub prob_oos_below_threshold: f64,
    /// Rank logits `lambda_c = ln(omega_bar_c / (1 - omega_bar_c))` across evaluated splits (len `C`).
    pub logits: Vec<f64>,
    /// Out-of-sample relative ranks `omega_bar_c in (0, 1)` of in-sample winners (len `C`).
    pub relative_ranks: Vec<f64>,
    /// In-sample scores `R_IS(n*_c)` of the selected winning model per split (len `C`).
    pub selected_is_scores: Vec<f64>,
    /// Out-of-sample scores `R_OOS(n*_c)` of the selected winning model per split (len `C`).
    pub selected_oos_scores: Vec<f64>,
    /// Winning model column indices `n*_c in 0..N` per split (len `C`).
    pub selected_models: Vec<usize>,
    /// Number of balanced splits `C` evaluated.
    pub n_combinations: usize,
    /// Number of contiguous blocks `S`.
    pub n_blocks: usize,
    /// Rows per block `L = T / S`.
    pub block_len: usize,
    /// Total observation rows `T`.
    pub n_obs: usize,
    /// Candidate model columns `N`.
    pub n_models: usize,
    /// `true` iff `C < C(S, S/2)` splits were deterministically subsampled via `seed`.
    pub subsampled: bool,
    /// Configured out-of-sample threshold `tau`.
    pub oos_threshold: f64,
}

#[derive(Clone, Copy)]
enum PairMode {
    Both,
    ForwardOnly,
    ReverseOnly,
}

struct PairTask {
    j_blocks: Vec<usize>,
    j_bar_blocks: Vec<usize>,
    mode: PairMode,
}

struct ValidatedPlan {
    t_len: usize,
    n_models: usize,
    n_blocks: usize,
    block_len: usize,
    subsampled: bool,
    n_combinations: usize,
    pairs: Vec<PairTask>,
}

#[derive(Clone, Copy)]
struct SplitOutcome {
    logit: f64,
    relative_rank: f64,
    selected_is_tilde: f64,
    selected_oos_tilde: f64,
    selected_is_score: f64,
    selected_oos_score: f64,
    selected_model: usize,
    overfit_twice: u8,
    below_threshold: bool,
}

#[derive(Clone, Copy)]
struct PairOutcome {
    first: SplitOutcome,
    second: Option<SplitOutcome>,
}

struct MeanBlocks {
    e_prescale: i32,
    mu_anchor: f64,
    max_abs_residual: f64,
    delta: Vec<f64>,
    r_bar: Vec<f64>,
    n_models: usize,
}

struct MeanScratch {
    sum: Vec<f64>,
    comp: Vec<f64>,
    scores_j: Vec<f64>,
    scores_jbar: Vec<f64>,
}

impl MeanScratch {
    fn new(n_models: usize) -> Self {
        Self {
            sum: vec![0.0; n_models],
            comp: vec![0.0; n_models],
            scores_j: vec![0.0; n_models],
            scores_jbar: vec![0.0; n_models],
        }
    }
}

struct StudBlocks {
    anchors: Vec<f64>,
    e_ds: Vec<i32>,
    block_mu: Vec<f64>,
    block_m2: Vec<f64>,
    n_models: usize,
    block_len: usize,
    denom_df: f64,
}

struct StudScratch {
    mu_sum: Vec<f64>,
    mu_comp: Vec<f64>,
    m2_sum: Vec<f64>,
    m2_comp: Vec<f64>,
    between_sum: Vec<f64>,
    between_comp: Vec<f64>,
    mu_j: Vec<f64>,
    scores_j: Vec<f64>,
    scores_jbar: Vec<f64>,
}

impl StudScratch {
    fn new(n_models: usize) -> Self {
        Self {
            mu_sum: vec![0.0; n_models],
            mu_comp: vec![0.0; n_models],
            m2_sum: vec![0.0; n_models],
            m2_comp: vec![0.0; n_models],
            between_sum: vec![0.0; n_models],
            between_comp: vec![0.0; n_models],
            mu_j: vec![0.0; n_models],
            scores_j: vec![0.0; n_models],
            scores_jbar: vec![0.0; n_models],
        }
    }
}

struct CustomScratch {
    buf: Vec<f64>,
    scores_j: Vec<f64>,
    scores_jbar: Vec<f64>,
}

impl CustomScratch {
    fn new(m_half: usize, n_models: usize) -> Self {
        Self {
            buf: vec![0.0; m_half],
            scores_j: vec![0.0; n_models],
            scores_jbar: vec![0.0; n_models],
        }
    }
}

#[inline]
fn neumaier_add_pair(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if t.is_finite() {
        if sum.abs() >= x.abs() {
            *comp += (*sum - t) + x;
        } else {
            *comp += (x - t) + *sum;
        }
    }
    *sum = t;
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn checked_central_binomial(s: usize) -> Option<u128> {
    let k = s / 2;
    let mut acc: u128 = 1;
    for i in 1..=k {
        let num = (s - k + i) as u128;
        let den = i as u128;
        let g = gcd_u128(num, den);
        acc = (acc / (den / g)).checked_mul(num / g)?;
    }
    Some(acc)
}

fn build_complement_from_subset(subset: &[usize], n_blocks: usize) -> (Vec<usize>, Vec<usize>) {
    let half_blocks = n_blocks / 2;
    let mut j_blocks = Vec::with_capacity(half_blocks);
    let mut j_bar_blocks = Vec::with_capacity(half_blocks);
    j_blocks.push(0);
    let mut sub_idx = 0_usize;
    for elem in 1..n_blocks {
        if sub_idx < subset.len() && subset[sub_idx] == elem {
            j_blocks.push(elem);
            sub_idx += 1;
        } else {
            j_bar_blocks.push(elem);
        }
    }
    (j_blocks, j_bar_blocks)
}

fn build_exact_pairs(n_blocks: usize, n_pairs: usize) -> Vec<PairTask> {
    let half_blocks = n_blocks / 2;
    let r_choose = half_blocks - 1;
    let mut pairs = Vec::with_capacity(n_pairs);

    if r_choose == 0 {
        pairs.push(PairTask {
            j_blocks: vec![0],
            j_bar_blocks: vec![1],
            mode: PairMode::Both,
        });
        return pairs;
    }

    let mut comb: Vec<usize> = (1..=r_choose).collect();
    loop {
        let (j_blocks, j_bar_blocks) = build_complement_from_subset(&comb, n_blocks);
        pairs.push(PairTask {
            j_blocks,
            j_bar_blocks,
            mode: PairMode::Both,
        });

        let mut pivot: Option<usize> = None;
        for pos in (0..r_choose).rev() {
            if comb[pos] < n_blocks - r_choose + pos {
                pivot = Some(pos);
                break;
            }
        }
        let Some(pos) = pivot else {
            break;
        };
        comb[pos] += 1;
        for q in (pos + 1)..r_choose {
            comb[q] = comb[q - 1] + 1;
        }
    }
    pairs
}

fn build_subsampled_pairs(
    n_blocks: usize,
    total_c_opt: Option<u128>,
    max_combinations: usize,
    seed: u64,
) -> SoResult<Vec<PairTask>> {
    let half_blocks = n_blocks / 2;
    let r_choose = half_blocks - 1;
    let p_tot = max_combinations.div_ceil(2);
    let mut rng = SoRng::seed(seed);
    let mut pairs = Vec::with_capacity(p_tot);

    if n_blocks <= 66 {
        let total_c = total_c_opt.ok_or_else(|| {
            SoError::NumericalInstability(format!(
                "cscv_overfitting_test: central binomial unexpectedly overflowed for n_blocks={n_blocks}"
            ))
        })?;
        let n_pairs_u64 = u64::try_from(total_c / 2).map_err(|_| {
            SoError::NumericalInstability(format!(
                "cscv_overfitting_test: pair count exceeds u64::MAX for n_blocks={n_blocks}"
            ))
        })?;
        let p_tot_u64 = p_tot as u64;

        let mut binom = vec![vec![0_u64; r_choose + 1]; n_blocks];
        for n in 0..n_blocks {
            binom[n][0] = 1;
            let max_j = n.min(r_choose);
            for j in 1..=max_j {
                binom[n][j] = if j == n {
                    1
                } else {
                    binom[n - 1][j - 1] + binom[n - 1][j]
                };
            }
        }

        // Floyd (1987) exact O(p_tot) without-replacement rank sampling.
        let mut selected = BTreeSet::<u64>::new();
        for j in (n_pairs_u64 - p_tot_u64)..n_pairs_u64 {
            let t = rng.gen_range_u64(j + 1)?;
            if !selected.insert(t) {
                selected.insert(j);
            }
        }

        // Lexicographic combinadic unranking over {1..n_blocks}.
        for mut rank in selected {
            let mut rem_k = r_choose;
            let mut j_blocks = Vec::with_capacity(half_blocks);
            let mut j_bar_blocks = Vec::with_capacity(half_blocks);
            j_blocks.push(0);
            for elem in 1..n_blocks {
                if rem_k > 0 {
                    let with_elem = binom[n_blocks - 1 - elem][rem_k - 1];
                    if rank < with_elem {
                        j_blocks.push(elem);
                        rem_k -= 1;
                    } else {
                        rank -= with_elem;
                        j_bar_blocks.push(elem);
                    }
                } else {
                    j_bar_blocks.push(elem);
                }
            }
            pairs.push(PairTask {
                j_blocks,
                j_bar_blocks,
                mode: PairMode::Both,
            });
        }
    } else {
        let mut pool: Vec<usize> = (1..n_blocks).collect();
        let pool_len = pool.len();
        let mut seen = BTreeSet::<Vec<usize>>::new();
        while seen.len() < p_tot {
            for i in 0..r_choose {
                let j = i + rng.gen_range_usize(pool_len - i)?;
                pool.swap(i, j);
            }
            let mut subset = pool[..r_choose].to_vec();
            subset.sort_unstable();
            seen.insert(subset);
        }
        for subset in seen {
            let (j_blocks, j_bar_blocks) = build_complement_from_subset(&subset, n_blocks);
            pairs.push(PairTask {
                j_blocks,
                j_bar_blocks,
                mode: PairMode::Both,
            });
        }
    }

    if !max_combinations.is_multiple_of(2) {
        let single_pos = rng.gen_range_usize(p_tot)?;
        let choose_comp = rng.gen_range_u64(2)? == 1;
        pairs[single_pos].mode = if choose_comp {
            PairMode::ReverseOnly
        } else {
            PairMode::ForwardOnly
        };
    }

    Ok(pairs)
}

fn validate_and_plan(
    scores: MatRef<'_, f64>,
    config: &CscvConfig,
    studentized_ddof: Option<usize>,
) -> SoResult<ValidatedPlan> {
    validate_finite_mat("cscv_overfitting_test::scores", scores)?;
    if !config.oos_threshold.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "CscvConfig::oos_threshold".to_owned(),
            index: 0,
        });
    }

    let t_len = scores.nrows();
    let n_models = scores.ncols();
    if n_models < 2 {
        return Err(SoError::InvalidInput(format!(
            "cscv_overfitting_test requires at least 2 candidate models, got {n_models}"
        )));
    }

    let n_blocks = config.n_blocks;
    if n_blocks < 2 || !n_blocks.is_multiple_of(2) {
        return Err(SoError::InvalidInput(format!(
            "CscvConfig::n_blocks must be an even integer >= 2, got {n_blocks}"
        )));
    }

    let half_blocks = n_blocks / 2;
    let min_t = match studentized_ddof {
        None => n_blocks,
        Some(ddof) => {
            let req_half = ddof.checked_add(1).ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "cscv_overfitting_test: studentized ddof={ddof} is too large"
                ))
            })?;
            let min_l = req_half.div_ceil(half_blocks).max(1);
            n_blocks.checked_mul(min_l).ok_or_else(|| {
                SoError::InvalidInput(format!(
                    "cscv_overfitting_test: minimum row count for n_blocks={n_blocks}, ddof={ddof} overflows usize"
                ))
            })?
        }
    };

    if t_len < min_t {
        return Err(SoError::InsufficientObservations {
            context: "cscv_overfitting_test".to_owned(),
            required: min_t,
            actual: t_len,
        });
    }

    let rem = t_len % n_blocks;
    if rem != 0 {
        let nearest = t_len - rem;
        return Err(SoError::InvalidInput(format!(
            "cscv_overfitting_test requires n_obs ({t_len}) to be evenly divisible by n_blocks ({n_blocks}); remainder is {rem} (nearest divisible row count: {nearest})"
        )));
    }

    if let Some(m) = config.max_combinations
        && !(2..=MAX_EVALUATED_COMBINATIONS).contains(&m)
    {
        return Err(SoError::InvalidInput(format!(
            "CscvConfig::max_combinations must lie in 2..={MAX_EVALUATED_COMBINATIONS}, got {m}"
        )));
    }

    let total_c_opt = checked_central_binomial(n_blocks);
    let exact_total = total_c_opt.and_then(|c| usize::try_from(c).ok());

    let (subsampled, n_combinations, pairs) = match (config.max_combinations, exact_total) {
        (None, Some(c)) if (c as u128) <= MAX_UNBOUNDED_COMBINATIONS => {
            let pairs = build_exact_pairs(n_blocks, c / 2);
            (false, c, pairs)
        }
        (None, _) => {
            return Err(SoError::InvalidInput(format!(
                "cscv_overfitting_test: exact enumeration for n_blocks={n_blocks} exceeds the unbounded cap of {MAX_UNBOUNDED_COMBINATIONS} splits; specify CscvConfig::max_combinations"
            )));
        }
        (Some(m), Some(c)) if c <= m => {
            let pairs = build_exact_pairs(n_blocks, c / 2);
            (false, c, pairs)
        }
        (Some(m), _) => {
            let pairs = build_subsampled_pairs(n_blocks, total_c_opt, m, config.seed)?;
            (true, m, pairs)
        }
    };

    Ok(ValidatedPlan {
        t_len,
        n_models,
        n_blocks,
        block_len: t_len / n_blocks,
        subsampled,
        n_combinations,
        pairs,
    })
}

fn evaluate_directed_split(
    r_is: &[f64],
    r_oos: &[f64],
    mu_anchor: f64,
    scaled_threshold: f64,
    e_prescale: i32,
) -> SoResult<SplitOutcome> {
    let n_models = r_is.len();
    let mut n_star = 0_usize;
    let mut best_is = r_is[0];
    for (n, &val) in r_is.iter().enumerate().skip(1) {
        if val > best_is {
            best_is = val;
            n_star = n;
        }
    }

    let v_oos = r_oos[n_star];
    let mut n_lt = 0_usize;
    let mut n_eq = 0_usize;
    let mut n_gt = 0_usize;
    for &val in r_oos {
        if val < v_oos {
            n_lt += 1;
        } else if val > v_oos {
            n_gt += 1;
        } else {
            n_eq += 1;
        }
    }

    let u = 2 * n_lt + n_eq + 1;
    let v = 2 * n_gt + n_eq + 1;
    let (logit, overfit_twice) = match u.cmp(&v) {
        Ordering::Equal => (0.0, 1_u8),
        Ordering::Greater => (((u as f64) / (v as f64)).ln(), 0_u8),
        Ordering::Less => (-(((v as f64) / (u as f64)).ln()), 2_u8),
    };
    let relative_rank = (u as f64) / (2.0 * ((n_models + 1) as f64));

    let thresh_shifted = scaled_threshold - mu_anchor;
    let below_threshold = if thresh_shifted.is_finite() {
        v_oos < thresh_shifted
    } else {
        scaled_threshold > mu_anchor
    };

    let selected_is_score = if e_prescale == 0 {
        mu_anchor + best_is
    } else {
        scale_by_pow2_exp(mu_anchor + best_is, e_prescale)
    };
    let selected_oos_score = if e_prescale == 0 {
        mu_anchor + v_oos
    } else {
        scale_by_pow2_exp(mu_anchor + v_oos, e_prescale)
    };
    if !selected_is_score.is_finite() || !selected_oos_score.is_finite() {
        return Err(SoError::NumericalInstability(
            "cscv_overfitting_test: unscaled split score overflowed f64".to_owned(),
        ));
    }

    Ok(SplitOutcome {
        logit,
        relative_rank,
        selected_is_tilde: best_is,
        selected_oos_tilde: v_oos,
        selected_is_score,
        selected_oos_score,
        selected_model: n_star,
        overfit_twice,
        below_threshold,
    })
}

fn evaluate_pair_outcomes(
    scores_j: &[f64],
    scores_jbar: &[f64],
    mode: PairMode,
    mu_anchor: f64,
    scaled_threshold: f64,
    e_prescale: i32,
) -> SoResult<PairOutcome> {
    match mode {
        PairMode::Both => Ok(PairOutcome {
            first: evaluate_directed_split(
                scores_j,
                scores_jbar,
                mu_anchor,
                scaled_threshold,
                e_prescale,
            )?,
            second: Some(evaluate_directed_split(
                scores_jbar,
                scores_j,
                mu_anchor,
                scaled_threshold,
                e_prescale,
            )?),
        }),
        PairMode::ForwardOnly => Ok(PairOutcome {
            first: evaluate_directed_split(
                scores_j,
                scores_jbar,
                mu_anchor,
                scaled_threshold,
                e_prescale,
            )?,
            second: None,
        }),
        PairMode::ReverseOnly => Ok(PairOutcome {
            first: evaluate_directed_split(
                scores_jbar,
                scores_j,
                mu_anchor,
                scaled_threshold,
                e_prescale,
            )?,
            second: None,
        }),
    }
}

fn prescale_threshold(oos_threshold: f64, e_prescale: i32) -> f64 {
    if e_prescale == 0 {
        return oos_threshold;
    }
    let scaled = scale_by_pow2_exp(oos_threshold, -e_prescale);
    if oos_threshold != 0.0 && scaled == 0.0 {
        f64::from_bits(1).copysign(oos_threshold)
    } else {
        scaled
    }
}

fn precompute_mean_blocks(
    col_data: &[f64],
    col_stride: usize,
    plan: &ValidatedPlan,
) -> SoResult<MeanBlocks> {
    let n_models = plan.n_models;
    let n_blocks = plan.n_blocks;
    let block_len = plan.block_len;
    let block_len_f = block_len as f64;

    let mut global_max_abs = 0.0_f64;
    for n in 0..n_models {
        let col = &col_data[n * col_stride..n * col_stride + plan.t_len];
        for &v in col {
            let av = v.abs();
            if av > global_max_abs {
                global_max_abs = av;
            }
        }
    }
    let e_prescale =
        if global_max_abs > 0.0 && (global_max_abs > 1.0e140 || global_max_abs < 1.0e-140) {
            pow2_exponent(global_max_abs)
        } else {
            0_i32
        };

    let mut scaled_col = if e_prescale != 0 {
        vec![0.0_f64; plan.t_len]
    } else {
        Vec::new()
    };

    let mut means = Vec::with_capacity(n_models);
    let mut mean_los = Vec::with_capacity(n_models);
    let mut r_bar = vec![0.0_f64; n_blocks * n_models];
    let mut max_abs_residual = 0.0_f64;

    for n in 0..n_models {
        let raw_col = &col_data[n * col_stride..n * col_stride + plan.t_len];
        let col: &[f64] = if e_prescale != 0 {
            for (dst, &v) in scaled_col.iter_mut().zip(raw_col.iter()) {
                *dst = scale_by_pow2_exp(v, -e_prescale);
            }
            &scaled_col
        } else {
            raw_col
        };

        let parts = accurate_mean_and_residuals(col)?;
        means.push(parts.mean);
        mean_los.push(parts.mean_lo);
        for &r in &parts.residuals {
            let ar = r.abs();
            if ar > max_abs_residual {
                max_abs_residual = ar;
            }
        }

        for s in 0..n_blocks {
            let block_slice = &parts.residuals[s * block_len..(s + 1) * block_len];
            let fast = NeumaierSum::from_slice(block_slice).sum() / block_len_f;
            r_bar[s * n_models + n] = if fast.is_finite() {
                fast
            } else {
                accurate_mean(block_slice)?
            };
        }
    }

    let mut mu_min = means[0];
    let mut mu_max = means[0];
    for &mu in &means[1..] {
        if mu < mu_min {
            mu_min = mu;
        }
        if mu > mu_max {
            mu_max = mu;
        }
    }
    let mu_anchor = sterbenz_anchor(mu_min, mu_max);

    let mut delta = Vec::with_capacity(n_models);
    for n in 0..n_models {
        delta.push((means[n] - mu_anchor) + mean_los[n]);
    }

    Ok(MeanBlocks {
        e_prescale,
        mu_anchor,
        max_abs_residual,
        delta,
        r_bar,
        n_models,
    })
}

fn eval_half_mean(
    blocks: &[usize],
    stats: &MeanBlocks,
    sum: &mut [f64],
    comp: &mut [f64],
    out: &mut [f64],
) {
    let n_models = stats.n_models;
    sum.fill(0.0);
    comp.fill(0.0);
    for &s in blocks {
        let row = &stats.r_bar[s * n_models..(s + 1) * n_models];
        for n in 0..n_models {
            neumaier_add_pair(&mut sum[n], &mut comp[n], row[n]);
        }
    }
    let inv_k = 1.0 / (blocks.len() as f64);
    for n in 0..n_models {
        out[n] = stats.delta[n] + (sum[n] + comp[n]) * inv_k;
    }
}

fn precompute_studentized_blocks(
    col_data: &[f64],
    col_stride: usize,
    plan: &ValidatedPlan,
    ddof: usize,
) -> SoResult<StudBlocks> {
    let n_models = plan.n_models;
    let n_blocks = plan.n_blocks;
    let block_len = plan.block_len;
    let block_len_f = block_len as f64;
    let m_half = (n_blocks / 2) * block_len;
    let denom_df = (m_half - ddof) as f64;

    let mut anchors = Vec::with_capacity(n_models);
    let mut e_ds = Vec::with_capacity(n_models);
    let mut block_mu = vec![0.0_f64; n_blocks * n_models];
    let mut block_m2 = vec![0.0_f64; n_blocks * n_models];

    for n in 0..n_models {
        let col = &col_data[n * col_stride..n * col_stride + plan.t_len];
        let mut col_min = col[0];
        let mut col_max = col[0];
        for &v in &col[1..] {
            if v < col_min {
                col_min = v;
            }
            if v > col_max {
                col_max = v;
            }
        }
        if col_min == col_max {
            return Err(SoError::InvalidInput(format!(
                "cscv_overfitting_test: column {n} is constant (zero variance) under Studentized metric"
            )));
        }

        let a_n = sterbenz_anchor(col_min, col_max);
        let max_d_n = (col_max - a_n).abs().max((col_min - a_n).abs());
        let e_d_n = pow2_exponent(max_d_n);
        anchors.push(a_n);
        e_ds.push(e_d_n);

        for s in 0..n_blocks {
            let block_slice = &col[s * block_len..(s + 1) * block_len];
            let mut sum_z = NeumaierSum::new();
            for &v in block_slice {
                sum_z.add(scale_by_pow2_exp(v - a_n, -e_d_n));
            }
            let mu_tilde = sum_z.sum() / block_len_f;

            let mut m2_sum = NeumaierSum::new();
            for &v in block_slice {
                let d = scale_by_pow2_exp(v - a_n, -e_d_n) - mu_tilde;
                m2_sum.add(d * d);
            }

            block_mu[s * n_models + n] = mu_tilde;
            block_m2[s * n_models + n] = m2_sum.sum();
        }
    }

    Ok(StudBlocks {
        anchors,
        e_ds,
        block_mu,
        block_m2,
        n_models,
        block_len,
        denom_df,
    })
}

fn eval_half_studentized(
    blocks: &[usize],
    stats: &StudBlocks,
    scratch: &mut StudScratch,
    write_to_j: bool,
) -> SoResult<()> {
    let n_models = stats.n_models;
    let inv_k = 1.0 / (blocks.len() as f64);
    let block_len_f = stats.block_len as f64;

    scratch.mu_sum.fill(0.0);
    scratch.mu_comp.fill(0.0);
    scratch.m2_sum.fill(0.0);
    scratch.m2_comp.fill(0.0);

    for &s in blocks {
        let mu_row = &stats.block_mu[s * n_models..(s + 1) * n_models];
        let m2_row = &stats.block_m2[s * n_models..(s + 1) * n_models];
        for n in 0..n_models {
            neumaier_add_pair(&mut scratch.mu_sum[n], &mut scratch.mu_comp[n], mu_row[n]);
            neumaier_add_pair(&mut scratch.m2_sum[n], &mut scratch.m2_comp[n], m2_row[n]);
        }
    }

    for n in 0..n_models {
        scratch.mu_j[n] = (scratch.mu_sum[n] + scratch.mu_comp[n]) * inv_k;
    }

    scratch.between_sum.fill(0.0);
    scratch.between_comp.fill(0.0);
    for &s in blocks {
        let mu_row = &stats.block_mu[s * n_models..(s + 1) * n_models];
        for n in 0..n_models {
            let diff = mu_row[n] - scratch.mu_j[n];
            neumaier_add_pair(
                &mut scratch.between_sum[n],
                &mut scratch.between_comp[n],
                diff * diff,
            );
        }
    }

    let out = if write_to_j {
        &mut scratch.scores_j
    } else {
        &mut scratch.scores_jbar
    };

    for (n, slot) in out.iter_mut().enumerate() {
        let ss_within = scratch.m2_sum[n] + scratch.m2_comp[n];
        let ss_between = block_len_f * (scratch.between_sum[n] + scratch.between_comp[n]);
        let ss_tilde = ss_within + ss_between;
        let s_tilde = (ss_tilde.max(0.0) / stats.denom_df).sqrt();
        if !s_tilde.is_finite() || s_tilde <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "cscv_overfitting_test: column {n} has zero variance on evaluated half-split under Studentized metric"
            )));
        }

        let a_n = stats.anchors[n];
        let e_d = stats.e_ds[n];
        let s_exp = pow2_exponent(s_tilde);
        let s_mant = scale_by_pow2_exp(s_tilde, -s_exp);
        let e_sd = e_d + s_exp;

        let mu_tilde = scratch.mu_j[n];
        let a_exp = (a_n != 0.0).then(|| pow2_exponent(a_n.abs()));
        let mu_exp = (mu_tilde != 0.0).then(|| e_d + pow2_exponent(mu_tilde.abs()));
        let e_num = match (a_exp, mu_exp) {
            (Some(ea), Some(em)) => ea.max(em),
            (Some(ea), None) => ea,
            (None, Some(em)) => em,
            (None, None) => 0,
        };
        let num_s = scale_by_pow2_exp(a_n, -e_num) + scale_by_pow2_exp(mu_tilde, e_d - e_num);
        let score = scale_by_pow2_exp(num_s / s_mant, e_num - e_sd);
        if !score.is_finite() {
            return Err(SoError::NumericalInstability(format!(
                "cscv_overfitting_test: studentized score overflowed f64 in column {n}"
            )));
        }
        *slot = score;
    }

    Ok(())
}

fn quantile_type7(sorted: &[f64], p: f64) -> f64 {
    let c = sorted.len();
    let h = p * ((c - 1) as f64);
    let i = (h.floor() as usize).min(c - 1);
    if i >= c - 1 {
        sorted[c - 1]
    } else {
        let gamma = h - (i as f64);
        (1.0 - gamma) * sorted[i] + gamma * sorted[i + 1]
    }
}

fn fit_degradation_ols(
    is_tilde: &[f64],
    oos_tilde: &[f64],
    mu_anchor: f64,
    noise_floor: f64,
    e_prescale: i32,
) -> SoResult<(f64, f64)> {
    let x_parts = accurate_mean_and_residuals(is_tilde)?;
    let y_parts = accurate_mean_and_residuals(oos_tilde)?;

    let max_dx = x_parts
        .residuals
        .iter()
        .fold(0.0_f64, |acc, &d| acc.max(d.abs()));
    let max_dy = y_parts
        .residuals
        .iter()
        .fold(0.0_f64, |acc, &d| acc.max(d.abs()));
    let max_abs_x = is_tilde.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let noise_scale = max_abs_x.max(noise_floor);

    if max_dx <= 64.0 * f64::EPSILON * noise_scale || max_dy == 0.0 {
        let intercept_scaled = mu_anchor + y_parts.mean;
        let intercept = if e_prescale == 0 {
            intercept_scaled
        } else {
            scale_by_pow2_exp(intercept_scaled, e_prescale)
        };
        if !intercept.is_finite() {
            return Err(SoError::NumericalInstability(
                "cscv_overfitting_test: degradation OLS intercept overflowed f64".to_owned(),
            ));
        }
        return Ok((0.0, intercept));
    }

    let e_dx = pow2_exponent(max_dx);
    let e_dy = pow2_exponent(max_dy);

    let mut s_uu = NeumaierSum::new();
    let mut s_uv = NeumaierSum::new();
    for (&dx, &dy) in x_parts.residuals.iter().zip(y_parts.residuals.iter()) {
        let u = scale_by_pow2_exp(dx, -e_dx);
        let v = scale_by_pow2_exp(dy, -e_dy);
        s_uu.add(u * u);
        s_uv.add(u * v);
    }

    let denom = s_uu.sum();
    if !denom.is_finite() || denom <= 0.0 {
        let intercept_scaled = mu_anchor + y_parts.mean;
        let intercept = if e_prescale == 0 {
            intercept_scaled
        } else {
            scale_by_pow2_exp(intercept_scaled, e_prescale)
        };
        if !intercept.is_finite() {
            return Err(SoError::NumericalInstability(
                "cscv_overfitting_test: degradation OLS intercept overflowed f64".to_owned(),
            ));
        }
        return Ok((0.0, intercept));
    }

    let slope = scale_by_pow2_exp(s_uv.sum() / denom, e_dy - e_dx);
    if !slope.is_finite() {
        return Err(SoError::NumericalInstability(
            "cscv_overfitting_test: degradation OLS slope overflowed f64".to_owned(),
        ));
    }
    let intercept_scaled = (y_parts.mean - slope * x_parts.mean) + (1.0 - slope) * mu_anchor;
    let intercept = if e_prescale == 0 {
        intercept_scaled
    } else {
        scale_by_pow2_exp(intercept_scaled, e_prescale)
    };
    if !intercept.is_finite() {
        return Err(SoError::NumericalInstability(
            "cscv_overfitting_test: degradation OLS intercept overflowed f64".to_owned(),
        ));
    }
    Ok((slope, intercept))
}

struct FinalizeSpec {
    mu_anchor: f64,
    noise_floor: f64,
    e_prescale: i32,
    oos_threshold: f64,
}

fn finalize_result(
    pair_results: Vec<SoResult<Option<PairOutcome>>>,
    plan: &ValidatedPlan,
    spec: FinalizeSpec,
) -> SoResult<CscvResult> {
    let c = plan.n_combinations;
    let mut logits = Vec::with_capacity(c);
    let mut relative_ranks = Vec::with_capacity(c);
    let mut selected_is_tilde = Vec::with_capacity(c);
    let mut selected_oos_tilde = Vec::with_capacity(c);
    let mut selected_is_scores = Vec::with_capacity(c);
    let mut selected_oos_scores = Vec::with_capacity(c);
    let mut selected_models = Vec::with_capacity(c);
    let mut overfit_twice_sum = 0_u64;
    let mut below_count = 0_u64;

    for item in pair_results {
        let outcome = item?.ok_or_else(|| {
            SoError::NumericalInstability(
                "cscv_overfitting_test: missing pair outcome after parallel evaluation".to_owned(),
            )
        })?;
        let mut push_split = |s: SplitOutcome| {
            logits.push(s.logit);
            relative_ranks.push(s.relative_rank);
            selected_is_tilde.push(s.selected_is_tilde);
            selected_oos_tilde.push(s.selected_oos_tilde);
            selected_is_scores.push(s.selected_is_score);
            selected_oos_scores.push(s.selected_oos_score);
            selected_models.push(s.selected_model);
            overfit_twice_sum += u64::from(s.overfit_twice);
            below_count += u64::from(s.below_threshold);
        };
        push_split(outcome.first);
        if let Some(second) = outcome.second {
            push_split(second);
        }
    }

    let p_overfit = (overfit_twice_sum as f64) / ((2 * c) as f64);
    let prob_oos_below_threshold = (below_count as f64) / (c as f64);

    let logit_parts = accurate_mean_and_residuals(&logits)?;
    let logit_mean = logit_parts.mean;
    let mut ss_logit = NeumaierSum::new();
    for &r in &logit_parts.residuals {
        ss_logit.add(r * r);
    }
    let ss_val = ss_logit.sum();
    let logit_std = if ss_val <= 0.0 {
        0.0
    } else {
        (ss_val / ((c - 1) as f64)).sqrt()
    };

    let mut sorted_logits = logits.clone();
    sorted_logits.sort_unstable_by(f64::total_cmp);
    let logit_q05 = quantile_type7(&sorted_logits, 0.05);
    let logit_q25 = quantile_type7(&sorted_logits, 0.25);
    let logit_median = quantile_type7(&sorted_logits, 0.50);
    let logit_q75 = quantile_type7(&sorted_logits, 0.75);
    let logit_q95 = quantile_type7(&sorted_logits, 0.95);

    let (degradation_slope, degradation_intercept) = fit_degradation_ols(
        &selected_is_tilde,
        &selected_oos_tilde,
        spec.mu_anchor,
        spec.noise_floor,
        spec.e_prescale,
    )?;

    Ok(CscvResult {
        p_overfit,
        logit_mean,
        logit_std,
        logit_median,
        logit_q05,
        logit_q25,
        logit_q75,
        logit_q95,
        degradation_slope,
        degradation_intercept,
        prob_oos_below_threshold,
        logits,
        relative_ranks,
        selected_is_scores,
        selected_oos_scores,
        selected_models,
        n_combinations: c,
        n_blocks: plan.n_blocks,
        block_len: plan.block_len,
        n_obs: plan.t_len,
        n_models: plan.n_models,
        subsampled: plan.subsampled,
        oos_threshold: spec.oos_threshold,
    })
}

fn normalize_col_major<'a>(
    scores: MatRef<'a, f64>,
    storage: &'a mut Option<Mat<f64>>,
) -> SoResult<(&'a [f64], usize)> {
    if let Some((src, stride)) = scores.try_strided_col_major() {
        return Ok((src, stride));
    }
    let mut owned =
        Mat::<f64>::try_zeros(scores.nrows(), scores.ncols()).map_err(so_linalg::map_error)?;
    owned
        .as_mut()
        .copy_from(scores)
        .map_err(so_linalg::map_error)?;
    *storage = Some(owned);
    let owned_ref = storage.as_ref().ok_or_else(|| {
        SoError::NumericalInstability(
            "cscv_overfitting_test: normalized column storage unavailable".to_owned(),
        )
    })?;
    owned_ref.as_ref().try_strided_col_major().ok_or_else(|| {
        SoError::NumericalInstability(
            "cscv_overfitting_test: normalized matrix is not column-major".to_owned(),
        )
    })
}

impl CscvConfig {
    /// Evaluate CSCV with a caller-supplied half-sample scoring closure `metric(&[f64]) -> SoResult<f64>`.
    ///
    /// Uses `self.n_blocks`, `self.max_combinations`, `self.oos_threshold`, and `self.seed`;
    /// the built-in `self.metric` field is ignored in favor of `metric`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `scores` or `oos_threshold` is non-finite, `scores` has fewer
    /// than 2 columns, `n_blocks` is odd or `< 2`, `n_obs < n_blocks` or `n_obs % n_blocks != 0`,
    /// `max_combinations` is out of range or unbounded exact enumeration exceeds the safety cap,
    /// or `metric` returns an error or non-finite value on any evaluated half-split.
    pub fn run_with_metric<F>(&self, scores: MatRef<'_, f64>, metric: F) -> SoResult<CscvResult>
    where
        F: Fn(&[f64]) -> SoResult<f64> + Sync,
    {
        let plan = validate_and_plan(scores, self, None)?;
        let mut owned_storage = None;
        let (col_data, col_stride) = normalize_col_major(scores, &mut owned_storage)?;
        let m_half = (plan.n_blocks / 2) * plan.block_len;
        let block_len = plan.block_len;
        let n_models = plan.n_models;
        let oos_threshold = self.oos_threshold;
        let first_err = AtomicUsize::new(usize::MAX);

        let pair_results: Vec<SoResult<Option<PairOutcome>>> = plan
            .pairs
            .par_iter()
            .enumerate()
            .map_init(
                || CustomScratch::new(m_half, n_models),
                |scratch, (pair_idx, pair)| {
                    if pair_idx >= first_err.load(AtomicOrdering::Relaxed) {
                        return Ok(None);
                    }
                    for n in 0..n_models {
                        let col = &col_data[n * col_stride..n * col_stride + plan.t_len];
                        let mut offset = 0_usize;
                        for &s in &pair.j_blocks {
                            let src = &col[s * block_len..(s + 1) * block_len];
                            scratch.buf[offset..offset + block_len].copy_from_slice(src);
                            offset += block_len;
                        }
                        let val_j = match metric(&scratch.buf) {
                            Ok(v) if v.is_finite() => v,
                            Ok(v) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                return Err(SoError::NumericalInstability(format!(
                                    "cscv_overfitting_test: custom metric produced non-finite score {v} for model {n}"
                                )));
                            }
                            Err(e) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                return Err(e);
                            }
                        };
                        scratch.scores_j[n] = val_j;

                        offset = 0;
                        for &s in &pair.j_bar_blocks {
                            let src = &col[s * block_len..(s + 1) * block_len];
                            scratch.buf[offset..offset + block_len].copy_from_slice(src);
                            offset += block_len;
                        }
                        let val_jbar = match metric(&scratch.buf) {
                            Ok(v) if v.is_finite() => v,
                            Ok(v) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                return Err(SoError::NumericalInstability(format!(
                                    "cscv_overfitting_test: custom metric produced non-finite score {v} for model {n}"
                                )));
                            }
                            Err(e) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                return Err(e);
                            }
                        };
                        scratch.scores_jbar[n] = val_jbar;
                    }

                    let outcome = match evaluate_pair_outcomes(
                        &scratch.scores_j,
                        &scratch.scores_jbar,
                        pair.mode,
                        0.0,
                        oos_threshold,
                        0,
                    ) {
                        Ok(o) => o,
                        Err(e) => {
                            first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                            return Err(e);
                        }
                    };
                    Ok(Some(outcome))
                },
            )
            .collect();

        finalize_result(
            pair_results,
            &plan,
            FinalizeSpec {
                mu_anchor: 0.0,
                noise_floor: 0.0,
                e_prescale: 0,
                oos_threshold,
            },
        )
    }
}

/// Run Combinatorially Symmetric Cross-Validation (CSCV) on a $T \times N$ model performance
/// score matrix (`higher = better`).
///
/// # Errors
///
/// Returns [`SoError`] if inputs contain non-finite values, `scores` has fewer than 2 columns,
/// `n_blocks` is odd or `< 2`, observation count is insufficient or not divisible by `n_blocks`,
/// `max_combinations` is invalid or unbounded exact enumeration exceeds the safety cap, or any
/// candidate column has zero variance under [`CscvMetric::Studentized`].
pub fn cscv_overfitting_test(scores: MatRef<'_, f64>, config: &CscvConfig) -> SoResult<CscvResult> {
    let stud_ddof = match config.metric {
        CscvMetric::Mean => None,
        CscvMetric::Studentized { ddof } => Some(ddof),
    };
    let plan = validate_and_plan(scores, config, stud_ddof)?;
    let mut owned_storage = None;
    let (col_data, col_stride) = normalize_col_major(scores, &mut owned_storage)?;
    let oos_threshold = config.oos_threshold;

    match config.metric {
        CscvMetric::Mean => {
            let stats = precompute_mean_blocks(col_data, col_stride, &plan)?;
            let mu_anchor = stats.mu_anchor;
            let e_prescale = stats.e_prescale;
            let scaled_threshold = prescale_threshold(oos_threshold, e_prescale);
            let n_models = plan.n_models;
            let first_err = AtomicUsize::new(usize::MAX);

            let pair_results: Vec<SoResult<Option<PairOutcome>>> = plan
                .pairs
                .par_iter()
                .enumerate()
                .map_init(
                    || MeanScratch::new(n_models),
                    |scratch, (pair_idx, pair)| {
                        if pair_idx >= first_err.load(AtomicOrdering::Relaxed) {
                            return Ok(None);
                        }
                        eval_half_mean(
                            &pair.j_blocks,
                            &stats,
                            &mut scratch.sum,
                            &mut scratch.comp,
                            &mut scratch.scores_j,
                        );
                        eval_half_mean(
                            &pair.j_bar_blocks,
                            &stats,
                            &mut scratch.sum,
                            &mut scratch.comp,
                            &mut scratch.scores_jbar,
                        );
                        match evaluate_pair_outcomes(
                            &scratch.scores_j,
                            &scratch.scores_jbar,
                            pair.mode,
                            mu_anchor,
                            scaled_threshold,
                            e_prescale,
                        ) {
                            Ok(o) => Ok(Some(o)),
                            Err(e) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                Err(e)
                            }
                        }
                    },
                )
                .collect();

            finalize_result(
                pair_results,
                &plan,
                FinalizeSpec {
                    mu_anchor,
                    noise_floor: stats.max_abs_residual,
                    e_prescale,
                    oos_threshold,
                },
            )
        }
        CscvMetric::Studentized { ddof } => {
            let stats = precompute_studentized_blocks(col_data, col_stride, &plan, ddof)?;
            let n_models = plan.n_models;
            let first_err = AtomicUsize::new(usize::MAX);

            let pair_results: Vec<SoResult<Option<PairOutcome>>> = plan
                .pairs
                .par_iter()
                .enumerate()
                .map_init(
                    || StudScratch::new(n_models),
                    |scratch, (pair_idx, pair)| {
                        if pair_idx >= first_err.load(AtomicOrdering::Relaxed) {
                            return Ok(None);
                        }
                        if let Err(e) = eval_half_studentized(&pair.j_blocks, &stats, scratch, true)
                        {
                            first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                            return Err(e);
                        }
                        if let Err(e) =
                            eval_half_studentized(&pair.j_bar_blocks, &stats, scratch, false)
                        {
                            first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                            return Err(e);
                        }
                        match evaluate_pair_outcomes(
                            &scratch.scores_j,
                            &scratch.scores_jbar,
                            pair.mode,
                            0.0,
                            oos_threshold,
                            0,
                        ) {
                            Ok(o) => Ok(Some(o)),
                            Err(e) => {
                                first_err.fetch_min(pair_idx, AtomicOrdering::Relaxed);
                                Err(e)
                            }
                        }
                    },
                )
                .collect();

            finalize_result(
                pair_results,
                &plan,
                FinalizeSpec {
                    mu_anchor: 0.0,
                    noise_floor: 1.0,
                    e_prescale: 0,
                    oos_threshold,
                },
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::{mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    /// Independent, unpruned textbook CSCV reference using direct row concatenation
    /// (zero shared Chan block statistics, equilibration, or anchor helpers).
    fn direct_reference_cscv(
        scores: MatRef<'_, f64>,
        n_blocks: usize,
        metric: CscvMetric,
        oos_threshold: f64,
    ) -> CscvResult {
        let t_len = scores.nrows();
        let n_models = scores.ncols();
        let block_len = t_len / n_blocks;
        let half_blocks = n_blocks / 2;
        let m_half = half_blocks * block_len;

        let eval_half = |blocks: &[usize]| -> Vec<f64> {
            let mut out = Vec::with_capacity(n_models);
            for n in 0..n_models {
                let mut col = Vec::with_capacity(m_half);
                for &s in blocks {
                    for r in 0..block_len {
                        col.push(scores[(s * block_len + r, n)]);
                    }
                }
                let mu = col.iter().sum::<f64>() / (m_half as f64);
                match metric {
                    CscvMetric::Mean => out.push(mu),
                    CscvMetric::Studentized { ddof } => {
                        let ss: f64 = col.iter().map(|&v| (v - mu) * (v - mu)).sum();
                        let sd = (ss / ((m_half - ddof) as f64)).sqrt();
                        out.push(mu / sd);
                    }
                }
            }
            out
        };

        let mut pairs: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        let r_choose = half_blocks - 1;
        if r_choose == 0 {
            pairs.push((vec![0], vec![1]));
        } else {
            let mut comb: Vec<usize> = (1..=r_choose).collect();
            loop {
                let mut j = vec![0];
                j.extend_from_slice(&comb);
                let j_bar: Vec<usize> = (1..n_blocks).filter(|x| !comb.contains(x)).collect();
                pairs.push((j, j_bar));
                let mut pivot = None;
                for pos in (0..r_choose).rev() {
                    if comb[pos] < n_blocks - r_choose + pos {
                        pivot = Some(pos);
                        break;
                    }
                }
                let Some(pos) = pivot else { break };
                comb[pos] += 1;
                for q in (pos + 1)..r_choose {
                    comb[q] = comb[q - 1] + 1;
                }
            }
        }

        let mut logits = Vec::new();
        let mut relative_ranks = Vec::new();
        let mut selected_is_scores = Vec::new();
        let mut selected_oos_scores = Vec::new();
        let mut selected_models = Vec::new();
        let mut p_acc = 0.0_f64;
        let mut loss_cnt = 0_usize;

        for (j, j_bar) in &pairs {
            let r_j = eval_half(j);
            let r_jb = eval_half(j_bar);
            for (r_is, r_oos) in [(&r_j, &r_jb), (&r_jb, &r_j)] {
                let mut n_star = 0;
                for n in 1..n_models {
                    if r_is[n] > r_is[n_star] {
                        n_star = n;
                    }
                }
                let v_oos = r_oos[n_star];
                let n_lt = r_oos.iter().filter(|&&v| v < v_oos).count();
                let n_eq = r_oos.iter().filter(|&&v| v == v_oos).count();
                let n_gt = r_oos.iter().filter(|&&v| v > v_oos).count();
                let u = 2 * n_lt + n_eq + 1;
                let v = 2 * n_gt + n_eq + 1;
                let lam = if u == v {
                    p_acc += 0.5;
                    0.0
                } else if u > v {
                    ((u as f64) / (v as f64)).ln()
                } else {
                    p_acc += 1.0;
                    -(((v as f64) / (u as f64)).ln())
                };
                if v_oos < oos_threshold {
                    loss_cnt += 1;
                }
                logits.push(lam);
                relative_ranks.push((u as f64) / (2.0 * ((n_models + 1) as f64)));
                selected_is_scores.push(r_is[n_star]);
                selected_oos_scores.push(v_oos);
                selected_models.push(n_star);
            }
        }

        let c = logits.len();
        let lm = logits.iter().sum::<f64>() / (c as f64);
        let lsd =
            (logits.iter().map(|&z| (z - lm) * (z - lm)).sum::<f64>() / ((c - 1) as f64)).sqrt();
        let mut sl = logits.clone();
        sl.sort_by(f64::total_cmp);
        let q = |p: f64| -> f64 {
            let h = p * ((c - 1) as f64);
            let i = h.floor() as usize;
            if i >= c - 1 {
                sl[c - 1]
            } else {
                let g = h - (i as f64);
                (1.0 - g) * sl[i] + g * sl[i + 1]
            }
        };

        let mx = selected_is_scores.iter().sum::<f64>() / (c as f64);
        let my = selected_oos_scores.iter().sum::<f64>() / (c as f64);
        let dx: Vec<f64> = selected_is_scores.iter().map(|&v| v - mx).collect();
        let dy: Vec<f64> = selected_oos_scores.iter().map(|&v| v - my).collect();
        let max_dx = dx.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let max_x = selected_is_scores
            .iter()
            .fold(0.0_f64, |a, &b| a.max(b.abs()));
        let noise_scale = match metric {
            CscvMetric::Mean => max_x,
            CscvMetric::Studentized { .. } => max_x.max(1.0),
        };
        let (slope, intercept) = if max_dx <= 64.0 * f64::EPSILON * noise_scale {
            (0.0, my)
        } else {
            let num: f64 = dx.iter().zip(dy.iter()).map(|(&a, &b)| a * b).sum();
            let den: f64 = dx.iter().map(|&a| a * a).sum();
            let b = num / den;
            (b, my - b * mx)
        };

        CscvResult {
            p_overfit: p_acc / (c as f64),
            logit_mean: lm,
            logit_std: lsd,
            logit_median: q(0.50),
            logit_q05: q(0.05),
            logit_q25: q(0.25),
            logit_q75: q(0.75),
            logit_q95: q(0.95),
            degradation_slope: slope,
            degradation_intercept: intercept,
            prob_oos_below_threshold: (loss_cnt as f64) / (c as f64),
            logits,
            relative_ranks,
            selected_is_scores,
            selected_oos_scores,
            selected_models,
            n_combinations: c,
            n_blocks,
            block_len,
            n_obs: t_len,
            n_models,
            subsampled: false,
            oos_threshold,
        }
    }

    fn random_matrix(t_len: usize, n_models: usize, seed: u64) -> Mat<f64> {
        let mut rng = SoRng::seed(seed);
        Mat::from_fn(t_len, n_models, |_, _| rng.standard_normal())
    }

    fn assert_results_close(got: &CscvResult, expected: &CscvResult, tol: f64) {
        assert_eq!(got.n_combinations, expected.n_combinations);
        assert_eq!(got.n_blocks, expected.n_blocks);
        assert_eq!(got.block_len, expected.block_len);
        assert_eq!(got.n_obs, expected.n_obs);
        assert_eq!(got.n_models, expected.n_models);
        assert_eq!(got.subsampled, expected.subsampled);
        assert_eq!(got.selected_models, expected.selected_models);
        assert_eq!(got.p_overfit, expected.p_overfit);
        assert_eq!(
            got.prob_oos_below_threshold,
            expected.prob_oos_below_threshold
        );
        assert!((got.logit_mean - expected.logit_mean).abs() <= tol);
        assert!((got.logit_std - expected.logit_std).abs() <= tol);
        assert!((got.logit_median - expected.logit_median).abs() <= tol);
        assert!((got.logit_q05 - expected.logit_q05).abs() <= tol);
        assert!((got.logit_q25 - expected.logit_q25).abs() <= tol);
        assert!((got.logit_q75 - expected.logit_q75).abs() <= tol);
        assert!((got.logit_q95 - expected.logit_q95).abs() <= tol);
        assert!((got.degradation_slope - expected.degradation_slope).abs() <= tol);
        assert!((got.degradation_intercept - expected.degradation_intercept).abs() <= tol);
        for (a, b) in got.logits.iter().zip(expected.logits.iter()) {
            assert!((a - b).abs() <= tol);
        }
        for (a, b) in got
            .relative_ranks
            .iter()
            .zip(expected.relative_ranks.iter())
        {
            assert!((a - b).abs() <= tol);
        }
        for (a, b) in got
            .selected_is_scores
            .iter()
            .zip(expected.selected_is_scores.iter())
        {
            assert!((a - b).abs() <= tol);
        }
        for (a, b) in got
            .selected_oos_scores
            .iter()
            .zip(expected.selected_oos_scores.iter())
        {
            assert!((a - b).abs() <= tol);
        }
    }

    fn assert_results_bitwise_equal(a: &CscvResult, b: &CscvResult) {
        assert_eq!(a.p_overfit.to_bits(), b.p_overfit.to_bits());
        assert_eq!(a.logit_mean.to_bits(), b.logit_mean.to_bits());
        assert_eq!(a.logit_std.to_bits(), b.logit_std.to_bits());
        assert_eq!(a.logit_median.to_bits(), b.logit_median.to_bits());
        assert_eq!(a.logit_q05.to_bits(), b.logit_q05.to_bits());
        assert_eq!(a.logit_q25.to_bits(), b.logit_q25.to_bits());
        assert_eq!(a.logit_q75.to_bits(), b.logit_q75.to_bits());
        assert_eq!(a.logit_q95.to_bits(), b.logit_q95.to_bits());
        assert_eq!(a.degradation_slope.to_bits(), b.degradation_slope.to_bits());
        assert_eq!(
            a.degradation_intercept.to_bits(),
            b.degradation_intercept.to_bits()
        );
        assert_eq!(
            a.prob_oos_below_threshold.to_bits(),
            b.prob_oos_below_threshold.to_bits()
        );
        assert_eq!(a.selected_models, b.selected_models);
        assert_eq!(a.logits.len(), b.logits.len());
        for (x, y) in a.logits.iter().zip(b.logits.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in a.relative_ranks.iter().zip(b.relative_ranks.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in a.selected_is_scores.iter().zip(b.selected_is_scores.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        for (x, y) in a
            .selected_oos_scores
            .iter()
            .zip(b.selected_oos_scores.iter())
        {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn exact_matches_direct_reference_and_custom_closure() {
        for &n_blocks in &[2_usize, 4, 6, 8] {
            let t_len = n_blocks * 6;
            let mat = random_matrix(t_len, 7, 100 + n_blocks as u64);
            for metric in [
                CscvMetric::Mean,
                CscvMetric::Studentized { ddof: 0 },
                CscvMetric::studentized(),
            ] {
                let cfg = CscvConfig {
                    n_blocks,
                    metric,
                    max_combinations: None,
                    oos_threshold: 0.05,
                    seed: 42,
                };
                let got = cscv_overfitting_test(mat.as_ref(), &cfg).expect("exact CSCV");
                let expected = direct_reference_cscv(mat.as_ref(), n_blocks, metric, 0.05);
                assert_results_close(&got, &expected, 1e-12);

                let custom = cfg
                    .run_with_metric(mat.as_ref(), |xs| {
                        let mu = xs.iter().sum::<f64>() / (xs.len() as f64);
                        match metric {
                            CscvMetric::Mean => Ok(mu),
                            CscvMetric::Studentized { ddof } => {
                                let ss: f64 = xs.iter().map(|&v| (v - mu) * (v - mu)).sum();
                                Ok(mu / (ss / ((xs.len() - ddof) as f64)).sqrt())
                            }
                        }
                    })
                    .expect("custom closure CSCV");
                assert_results_close(&custom, &expected, 1e-12);
            }
        }
    }

    #[test]
    fn null_mc_even_and_odd_n_unbiased() {
        for &n_models in &[8_usize, 5_usize] {
            for metric in [CscvMetric::Mean, CscvMetric::studentized()] {
                let cfg = CscvConfig {
                    n_blocks: 8,
                    metric,
                    max_combinations: None,
                    oos_threshold: 0.0,
                    seed: 42,
                };
                let r_mc = 120_usize;
                let mut sum_p = 0.0_f64;
                let mut sum_lm = 0.0_f64;
                for r in 0..r_mc {
                    let mat = random_matrix(128, n_models, 2026_0800 + r as u64);
                    let res = cscv_overfitting_test(mat.as_ref(), &cfg).expect("null MC");
                    assert_eq!(res.n_combinations, 70);
                    sum_p += res.p_overfit;
                    sum_lm += res.logit_mean;
                }
                let mean_p = sum_p / (r_mc as f64);
                let mean_lm = sum_lm / (r_mc as f64);
                assert!(
                    (mean_p - 0.50).abs() <= 0.045,
                    "null MC p_overfit bias for N={n_models}, metric={metric:?}: mean_p={mean_p}"
                );
                assert!(
                    mean_lm.abs() <= 0.12,
                    "null MC logit_mean bias for N={n_models}, metric={metric:?}: mean_lm={mean_lm}"
                );
            }
        }
    }

    #[test]
    fn dominant_signal_h1_mc_and_s16_exact() {
        let r_mc = 50_usize;
        for metric in [CscvMetric::Mean, CscvMetric::studentized()] {
            let cfg = CscvConfig {
                n_blocks: 8,
                metric,
                max_combinations: None,
                oos_threshold: 0.0,
                seed: 42,
            };
            let mut sum_p = 0.0_f64;
            for r in 0..r_mc {
                let mut rng = SoRng::seed(2026_0900 + r as u64);
                let mat = Mat::from_fn(256, 10, |_, j| {
                    let z = rng.standard_normal();
                    if j == 0 { 1.25 + z } else { z }
                });
                let res = cscv_overfitting_test(mat.as_ref(), &cfg).expect("H1 MC");
                sum_p += res.p_overfit;
                assert_eq!(res.prob_oos_below_threshold, 0.0);
            }
            let mean_p = sum_p / (r_mc as f64);
            assert!(
                mean_p <= 0.01,
                "H1 MC p_overfit too high for {metric:?}: {mean_p}"
            );
        }

        let mut rng = SoRng::seed(2026_0999);
        let mat_s16 = Mat::from_fn(256, 10, |_, j| {
            let z = rng.standard_normal();
            if j == 0 { 1.25 + z } else { z }
        });
        let cfg_s16 = CscvConfig {
            n_blocks: 16,
            metric: CscvMetric::studentized(),
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        };
        let res_s16 = cscv_overfitting_test(mat_s16.as_ref(), &cfg_s16).expect("S=16 H1");
        assert_eq!(res_s16.n_combinations, 12_870);
        assert!(!res_s16.subsampled);
        assert_eq!(res_s16.p_overfit, 0.0);
        assert!(res_s16.logit_median >= (10.0_f64).ln() - 1e-12);
        assert_eq!(res_s16.prob_oos_below_threshold, 0.0);
    }

    #[test]
    fn subsampling_unbiasedness_determinism_and_large_s() {
        let mat = random_matrix(160, 8, 7777);
        let exact_cfg = CscvConfig {
            n_blocks: 16,
            metric: CscvMetric::Mean,
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        };
        let exact = cscv_overfitting_test(mat.as_ref(), &exact_cfg).expect("exact S=16");
        assert_eq!(exact.n_combinations, 12_870);
        assert!(!exact.subsampled);

        for &m in &[1_000_usize, 501_usize] {
            let sub_cfg = CscvConfig {
                max_combinations: Some(m),
                seed: 2026,
                ..exact_cfg.clone()
            };
            let r1 = cscv_overfitting_test(mat.as_ref(), &sub_cfg).expect("subsampled 1");
            let r2 = cscv_overfitting_test(mat.as_ref(), &sub_cfg).expect("subsampled 2");
            assert!(r1.subsampled);
            assert_eq!(r1.n_combinations, m);
            assert_eq!(r1.logits.len(), m);
            assert_results_bitwise_equal(&r1, &r2);
            assert!(
                (r1.p_overfit - exact.p_overfit).abs() <= 0.05,
                "subsampled m={m} p_overfit={} vs exact={}",
                r1.p_overfit,
                exact.p_overfit
            );
        }

        // Verify all subsampled pairs are distinct and S > 66 and S > 132 paths work cleanly.
        let pairs_small =
            build_subsampled_pairs(16, checked_central_binomial(16), 1_000, 99).expect("pairs 16");
        let uniq_small: BTreeSet<&Vec<usize>> = pairs_small.iter().map(|p| &p.j_blocks).collect();
        assert_eq!(uniq_small.len(), 500);

        for &(s_large, m_sub) in &[(70_usize, 100_usize), (70, 101), (136, 64)] {
            let mat_big = random_matrix(s_large * 2, 4, 8800 + s_large as u64);
            let cfg_big = CscvConfig {
                n_blocks: s_large,
                metric: CscvMetric::Mean,
                max_combinations: Some(m_sub),
                oos_threshold: 0.0,
                seed: 123,
            };
            let res_big = cscv_overfitting_test(mat_big.as_ref(), &cfg_big).expect("large S");
            assert!(res_big.subsampled);
            assert_eq!(res_big.n_combinations, m_sub);
            assert_eq!(res_big.logits.len(), m_sub);
            assert!(res_big.p_overfit.is_finite());
        }
    }

    #[test]
    fn thread_1t_4t_and_row_col_layout_bitwise_parity() {
        let mat = random_matrix(120, 6, 4040);
        let row_buf = mat_to_row_major(mat.as_ref());
        let row_ref = mat_ref_row_major(&row_buf, 120, 6).expect("row ref");
        let mut col_buf = Vec::with_capacity(120 * 6);
        for j in 0..6 {
            for i in 0..120 {
                col_buf.push(mat[(i, j)]);
            }
        }
        let col_ref = mat_ref_col_major(&col_buf, 120, 6).expect("col ref");

        for cfg in [
            CscvConfig {
                n_blocks: 10,
                metric: CscvMetric::Mean,
                max_combinations: None,
                oos_threshold: 0.0,
                seed: 42,
            },
            CscvConfig {
                n_blocks: 10,
                metric: CscvMetric::studentized(),
                max_combinations: None,
                oos_threshold: 0.0,
                seed: 42,
            },
            CscvConfig {
                n_blocks: 12,
                metric: CscvMetric::studentized(),
                max_combinations: Some(251),
                oos_threshold: 0.1,
                seed: 77,
            },
        ] {
            let r_row = cscv_overfitting_test(row_ref, &cfg).expect("row major");
            let r_col = cscv_overfitting_test(col_ref, &cfg).expect("col major");
            assert_results_bitwise_equal(&r_row, &r_col);

            let pool1 = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1T pool");
            let pool4 = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .expect("4T pool");
            let r_1t = pool1
                .install(|| cscv_overfitting_test(col_ref, &cfg))
                .expect("1T run");
            let r_4t = pool4
                .install(|| cscv_overfitting_test(col_ref, &cfg))
                .expect("4T run");
            assert_results_bitwise_equal(&r_1t, &r_4t);
        }

        // Layout parity for run_with_metric as well.
        let cfg = CscvConfig {
            n_blocks: 8,
            ..CscvConfig::default()
        };
        let c_row = cfg
            .run_with_metric(row_ref, |xs| Ok(xs.iter().sum::<f64>() / (xs.len() as f64)))
            .expect("custom row");
        let c_col = cfg
            .run_with_metric(col_ref, |xs| Ok(xs.iter().sum::<f64>() / (xs.len() as f64)))
            .expect("custom col");
        assert_results_bitwise_equal(&c_row, &c_col);
    }

    #[test]
    fn scale_shift_permutation_and_block_reversal_invariances() {
        let mat = random_matrix(96, 6, 5150);

        // 1. Dyadic scale (2^-1000, 2^+950) bitwise invariance and non-dyadic 3.7 under Studentized.
        let stud_cfg = CscvConfig {
            n_blocks: 8,
            metric: CscvMetric::studentized(),
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        };
        let base_stud = cscv_overfitting_test(mat.as_ref(), &stud_cfg).expect("base stud");
        for &exp in &[-1000_i32, 950_i32] {
            let scaled = Mat::from_fn(96, 6, |i, j| scale_by_pow2_exp(mat[(i, j)], exp));
            let res_s = cscv_overfitting_test(scaled.as_ref(), &stud_cfg).expect("dyadic stud");
            assert_results_bitwise_equal(&base_stud, &res_s);
        }
        let scaled_37 = Mat::from_fn(96, 6, |i, j| 3.7 * mat[(i, j)]);
        let res_37 = cscv_overfitting_test(scaled_37.as_ref(), &stud_cfg).expect("3.7 stud");
        assert_results_close(&base_stud, &res_37, 1e-12);

        // 2. Common affine shift (+1e10) and scaling under Mean.
        // Quantize inputs to 2^-15 so `2.5 * x + 1e10` is lossless in IEEE-754 f64
        // (ULP at 1e10 is 2^-19), isolating CSCV's internal shift invariance to <= 1e-12.
        let mat_exact = Mat::from_fn(96, 6, |i, j| (mat[(i, j)] * 32_768.0).round() / 32_768.0);
        let mean_cfg = CscvConfig {
            n_blocks: 8,
            metric: CscvMetric::Mean,
            max_combinations: None,
            oos_threshold: 0.0625,
            seed: 42,
        };
        let base_mean = cscv_overfitting_test(mat_exact.as_ref(), &mean_cfg).expect("base mean");
        let alpha = 2.5_f64;
        let beta = 1.0e10_f64;
        let shifted = Mat::from_fn(96, 6, |i, j| alpha * mat_exact[(i, j)] + beta);
        let shifted_cfg = CscvConfig {
            oos_threshold: alpha * 0.0625 + beta,
            ..mean_cfg.clone()
        };
        let res_shift = cscv_overfitting_test(shifted.as_ref(), &shifted_cfg).expect("shift mean");
        assert_eq!(res_shift.p_overfit, base_mean.p_overfit);
        assert_eq!(
            res_shift.prob_oos_below_threshold,
            base_mean.prob_oos_below_threshold
        );
        assert_eq!(res_shift.selected_models, base_mean.selected_models);
        assert!((res_shift.logit_mean - base_mean.logit_mean).abs() <= 1e-12);
        assert!((res_shift.logit_std - base_mean.logit_std).abs() <= 1e-12);
        assert!((res_shift.degradation_slope - base_mean.degradation_slope).abs() <= 1e-12);
        for (a, b) in res_shift.logits.iter().zip(base_mean.logits.iter()) {
            assert!((a - b).abs() <= 1e-12);
        }

        // 3. Column permutation invariance.
        let perm = [3_usize, 5, 0, 4, 1, 2];
        let mut inv_perm = [0_usize; 6];
        for (new_idx, &old_idx) in perm.iter().enumerate() {
            inv_perm[old_idx] = new_idx;
        }
        let mat_perm = Mat::from_fn(96, 6, |i, j| mat[(i, perm[j])]);
        let res_perm = cscv_overfitting_test(mat_perm.as_ref(), &stud_cfg).expect("perm");
        assert!((res_perm.p_overfit - base_stud.p_overfit).abs() <= 1e-14);
        assert!((res_perm.logit_mean - base_stud.logit_mean).abs() <= 1e-14);
        assert!((res_perm.degradation_slope - base_stud.degradation_slope).abs() <= 1e-14);
        assert!((res_perm.degradation_intercept - base_stud.degradation_intercept).abs() <= 1e-14);
        for (c, (&a, &b)) in res_perm
            .logits
            .iter()
            .zip(base_stud.logits.iter())
            .enumerate()
        {
            assert!((a - b).abs() <= 1e-14);
            assert_eq!(
                res_perm.selected_models[c],
                inv_perm[base_stud.selected_models[c]]
            );
        }

        // 4. Time-reversal and block-permutation invariance on sorted logits & scalar summaries.
        let mat_rev = Mat::from_fn(96, 6, |i, j| mat[(95 - i, j)]);
        let res_rev = cscv_overfitting_test(mat_rev.as_ref(), &stud_cfg).expect("rev");
        let block_perm = [5_usize, 2, 7, 0, 4, 1, 6, 3];
        let block_len = 12_usize;
        let mat_bperm = Mat::from_fn(96, 6, |i, j| {
            let b = i / block_len;
            let r = i % block_len;
            mat[(block_perm[b] * block_len + r, j)]
        });
        let res_bperm = cscv_overfitting_test(mat_bperm.as_ref(), &stud_cfg).expect("bperm");

        let mut base_sorted = base_stud.logits.clone();
        base_sorted.sort_by(f64::total_cmp);
        for other in [&res_rev, &res_bperm] {
            assert!((other.p_overfit - base_stud.p_overfit).abs() <= 1e-12);
            assert!((other.logit_mean - base_stud.logit_mean).abs() <= 1e-12);
            assert!((other.logit_std - base_stud.logit_std).abs() <= 1e-12);
            assert!((other.logit_median - base_stud.logit_median).abs() <= 1e-12);
            assert!((other.degradation_slope - base_stud.degradation_slope).abs() <= 1e-12);
            assert!((other.degradation_intercept - base_stud.degradation_intercept).abs() <= 1e-12);
            assert!(
                (other.prob_oos_below_threshold - base_stud.prob_oos_below_threshold).abs()
                    <= 1e-12
            );
            let mut other_sorted = other.logits.clone();
            other_sorted.sort_by(f64::total_cmp);
            for (a, b) in other_sorted.iter().zip(base_sorted.iter()) {
                assert!((a - b).abs() <= 1e-12);
            }
        }
    }

    #[test]
    fn negative_tests_and_all_13_boundary_contracts() {
        // Negative 1: Odd-N (N=3, N=5) identical columns -> exact p_overfit == 0.5, logits == 0.0.
        for &n_models in &[3_usize, 5_usize] {
            let ident = Mat::from_fn(24, n_models, |t, _| t as f64);
            let cfg = CscvConfig {
                n_blocks: 6,
                metric: CscvMetric::Mean,
                ..CscvConfig::default()
            };
            let res = cscv_overfitting_test(ident.as_ref(), &cfg).expect("identical cols");
            assert_eq!(res.p_overfit, 0.5);
            assert_eq!(res.logits, vec![0.0; res.n_combinations]);
            assert_eq!(res.relative_ranks, vec![0.5; res.n_combinations]);
        }

        // Negative 2: Repeated identical blocks -> Constant-IS guard gives slope == 0.0.
        let rep = Mat::from_fn(32, 4, |t, j| ((t % 4) as f64) + 0.5 * (j as f64));
        let cfg_rep = CscvConfig {
            n_blocks: 8,
            metric: CscvMetric::Mean,
            ..CscvConfig::default()
        };
        let res_rep = cscv_overfitting_test(rep.as_ref(), &cfg_rep).expect("repeated blocks");
        assert_eq!(res_rep.degradation_slope, 0.0);
        let expected_mean_oos =
            res_rep.selected_oos_scores.iter().sum::<f64>() / (res_rep.n_combinations as f64);
        assert!((res_rep.degradation_intercept - expected_mean_oos).abs() <= 1e-12);

        // Negative 3: Anti-persistent selection trap (S = 2, N = 32) -> p_overfit == 1.0,
        // logits == [-ln(32), -ln(32)], degradation_slope == -1.0.
        let trap = Mat::from_fn(32, 32, |t, n| {
            let sign = if t < 16 { 1.0 } else { -1.0 };
            sign * ((n + 1) as f64)
        });
        let cfg_trap = CscvConfig {
            n_blocks: 2,
            metric: CscvMetric::Mean,
            ..CscvConfig::default()
        };
        let res_trap = cscv_overfitting_test(trap.as_ref(), &cfg_trap).expect("overfit trap");
        assert_eq!(res_trap.p_overfit, 1.0);
        let neg_ln_32 = -(32.0_f64).ln();
        assert!((res_trap.logits[0] - neg_ln_32).abs() <= 1e-14);
        assert!((res_trap.logits[1] - neg_ln_32).abs() <= 1e-14);
        assert!((res_trap.degradation_slope - (-1.0)).abs() <= 1e-12);

        // Boundary 1: Non-finite matrix entry (NaN, +Inf, -Inf).
        for &bad_val in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut m = random_matrix(16, 3, 11);
            m[(5, 1)] = bad_val;
            let cfg = CscvConfig {
                n_blocks: 4,
                ..CscvConfig::default()
            };
            assert!(matches!(
                cscv_overfitting_test(m.as_ref(), &cfg),
                Err(SoError::NonFiniteInput { .. })
            ));
        }

        // Boundary 2: Non-finite oos_threshold.
        let good = random_matrix(16, 3, 12);
        for &bad_tau in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let cfg = CscvConfig {
                n_blocks: 4,
                oos_threshold: bad_tau,
                ..CscvConfig::default()
            };
            assert!(matches!(
                cscv_overfitting_test(good.as_ref(), &cfg),
                Err(SoError::NonFiniteInput { ref name, index: 0 }) if name == "CscvConfig::oos_threshold"
            ));
        }

        // Boundary 3: Fewer than 2 models.
        let one_col = random_matrix(16, 1, 13);
        let cfg4 = CscvConfig {
            n_blocks: 4,
            ..CscvConfig::default()
        };
        assert!(matches!(
            cscv_overfitting_test(one_col.as_ref(), &cfg4),
            Err(SoError::InvalidInput(_))
        ));

        // Boundary 4: Invalid block count (0, 1, 3, 5).
        for &bad_s in &[0_usize, 1, 3, 5] {
            let cfg = CscvConfig {
                n_blocks: bad_s,
                ..CscvConfig::default()
            };
            assert!(matches!(
                cscv_overfitting_test(good.as_ref(), &cfg),
                Err(SoError::InvalidInput(_))
            ));
        }

        // Boundary 5: Too few rows (Mean T < S; Studentized T < S * ceil((ddof + 1) / K)).
        let tiny_mean = random_matrix(4, 3, 14);
        assert!(matches!(
            cscv_overfitting_test(
                tiny_mean.as_ref(),
                &CscvConfig {
                    n_blocks: 6,
                    ..CscvConfig::default()
                }
            ),
            Err(SoError::InsufficientObservations {
                required: 6,
                actual: 4,
                ..
            })
        ));
        let tiny_stud = random_matrix(2, 3, 15);
        assert!(matches!(
            cscv_overfitting_test(
                tiny_stud.as_ref(),
                &CscvConfig {
                    n_blocks: 2,
                    metric: CscvMetric::Studentized { ddof: 1 },
                    ..CscvConfig::default()
                }
            ),
            Err(SoError::InsufficientObservations {
                required: 4,
                actual: 2,
                ..
            })
        ));

        // Boundary 6: Non-divisible row count (T >= min_t and T % S != 0).
        let non_div = random_matrix(18, 3, 16);
        assert!(matches!(
            cscv_overfitting_test(non_div.as_ref(), &cfg4),
            Err(SoError::InvalidInput(_))
        ));

        // Boundary 7: Invalid max_combinations (0, 1, > 10_000_000).
        for &bad_m in &[0_usize, 1, MAX_EVALUATED_COMBINATIONS + 1] {
            let cfg = CscvConfig {
                n_blocks: 4,
                max_combinations: Some(bad_m),
                ..CscvConfig::default()
            };
            assert!(matches!(
                cscv_overfitting_test(good.as_ref(), &cfg),
                Err(SoError::InvalidInput(_))
            ));
        }

        // Boundary 8: Unbounded large-S exact mode (S = 24, max_combinations = None).
        let mat24 = random_matrix(48, 2, 17);
        assert!(matches!(
            cscv_overfitting_test(
                mat24.as_ref(),
                &CscvConfig {
                    n_blocks: 24,
                    max_combinations: None,
                    ..CscvConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Boundary 9: Global zero variance under Studentized.
        let const_col = Mat::from_fn(16, 2, |t, j| if j == 0 { 3.25 } else { t as f64 });
        assert!(matches!(
            cscv_overfitting_test(
                const_col.as_ref(),
                &CscvConfig {
                    n_blocks: 4,
                    metric: CscvMetric::studentized(),
                    ..CscvConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Boundary 10: Half-split zero variance under Studentized (non-zero global variance).
        let half_const = Mat::from_fn(16, 2, |t, j| {
            if j == 0 {
                if t < 8 { 0.0 } else { 1.0 }
            } else {
                (t as f64) * 0.7 - 2.0
            }
        });
        assert!(matches!(
            cscv_overfitting_test(
                half_const.as_ref(),
                &CscvConfig {
                    n_blocks: 4,
                    metric: CscvMetric::studentized(),
                    ..CscvConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));

        // Boundary 11: Custom closure error propagation & non-finite return (deterministic p_min).
        let err_nonfinite = cfg4.run_with_metric(good.as_ref(), |_| Ok(f64::NAN));
        assert!(matches!(
            err_nonfinite,
            Err(SoError::NumericalInstability(_))
        ));

        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1T");
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4T");
        let custom_err_fn = |xs: &[f64]| -> SoResult<f64> {
            let s = xs.iter().sum::<f64>();
            if s > 0.0 {
                Err(SoError::InvalidInput(format!("positive half sum {s:.6}")))
            } else {
                Ok(s)
            }
        };
        let e1 = pool1.install(|| cfg4.run_with_metric(good.as_ref(), custom_err_fn));
        let e4 = pool4.install(|| cfg4.run_with_metric(good.as_ref(), custom_err_fn));
        assert_eq!(e1, e4);
        assert!(matches!(e1, Err(SoError::InvalidInput(_))));
    }

    #[test]
    fn mean_extreme_scales_subnormals_and_huge_overflow_regressions() {
        // 1. Finding 1 regression: anti-persistent trap at small/subnormal scales under Mean
        //    and run_with_metric must preserve exact degradation_slope == -1.0 (not 0.0).
        let base_trap = Mat::from_fn(32, 32, |t, n| {
            let sign = if t < 16 { 1.0 } else { -1.0 };
            sign * ((n + 1) as f64)
        });
        let cfg_trap = CscvConfig {
            n_blocks: 2,
            metric: CscvMetric::Mean,
            ..CscvConfig::default()
        };
        for &alpha in &[
            1.0e-20_f64,
            1.0e-140,
            scale_by_pow2_exp(1.0, -1000),
            scale_by_pow2_exp(1.0, -1060),
        ] {
            let scaled_trap = Mat::from_fn(32, 32, |t, n| base_trap[(t, n)] * alpha);
            let res_m =
                cscv_overfitting_test(scaled_trap.as_ref(), &cfg_trap).expect("small-scale mean");
            assert_eq!(res_m.p_overfit, 1.0);
            assert!(
                (res_m.degradation_slope - (-1.0)).abs() <= 1e-12,
                "Mean slope failed at alpha={alpha:.3e}: got {}",
                res_m.degradation_slope
            );

            // For normal scales (>= 2^-1000), run_with_metric must also preserve slope == -1.0.
            if alpha >= scale_by_pow2_exp(1.0, -1000) {
                let res_c = cfg_trap
                    .run_with_metric(scaled_trap.as_ref(), |xs| {
                        Ok(xs.iter().sum::<f64>() / (xs.len() as f64))
                    })
                    .expect("small-scale custom");
                assert_eq!(res_c.p_overfit, 1.0);
                assert!(
                    (res_c.degradation_slope - (-1.0)).abs() <= 1e-12,
                    "run_with_metric slope failed at alpha={alpha:.3e}: got {}",
                    res_c.degradation_slope
                );
            }
        }

        // 2. Finding 2 regression: Mean dyadic scale invariance across 2^-1000, 2^-1060 (deep
        //    subnormal), and 2^+950.
        let mat = random_matrix(64, 6, 9091);
        let cfg_mean = CscvConfig {
            n_blocks: 8,
            metric: CscvMetric::Mean,
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        };
        let base_mean = cscv_overfitting_test(mat.as_ref(), &cfg_mean).expect("base mean");
        for &exp in &[-1000_i32, -1060_i32, 950_i32] {
            let scaled = Mat::from_fn(64, 6, |i, j| scale_by_pow2_exp(mat[(i, j)], exp));
            let res_s = cscv_overfitting_test(scaled.as_ref(), &cfg_mean).expect("dyadic mean");
            // Deep subnormal input rounding at 2^-1060 preserves ~14+ bits of input mantissa;
            // normal dyadic scales (-1000, +950) are exact (<= 1e-12).
            let tol = if exp == -1060 { 1e-3 } else { 1e-12 };
            assert!((res_s.p_overfit - base_mean.p_overfit).abs() <= tol);
            assert!((res_s.logit_mean - base_mean.logit_mean).abs() <= tol);
            assert!((res_s.degradation_slope - base_mean.degradation_slope).abs() <= tol);
            assert!(res_s.degradation_intercept.is_finite());
        }

        // Exact lossless subnormal check at 2^-1060 on 8-bit quantized inputs: 0-ULP invariant!
        let mat_q = Mat::from_fn(64, 6, |i, j| (mat[(i, j)] * 16.0).round() / 16.0);
        let base_q = cscv_overfitting_test(mat_q.as_ref(), &cfg_mean).expect("base quantized");
        let sub_q = Mat::from_fn(64, 6, |i, j| scale_by_pow2_exp(mat_q[(i, j)], -1060));
        let res_sub_q = cscv_overfitting_test(sub_q.as_ref(), &cfg_mean).expect("subnormal exact");
        assert_eq!(res_sub_q.p_overfit, base_q.p_overfit);
        assert_eq!(res_sub_q.selected_models, base_q.selected_models);
        assert!((res_sub_q.logit_mean - base_q.logit_mean).abs() <= 1e-12);
        assert!((res_sub_q.degradation_slope - base_q.degradation_slope).abs() <= 1e-12);

        // 3. Finding 2 regression: near-f64::MAX block sum [1.2e308, 1.2e308, -1.2e308, -1.2e308]
        //    must NOT overflow intermediate sums or emit bogus NonFiniteInput.
        let huge = Mat::from_fn(4, 2, |t, j| {
            if j == 0 {
                (t + 1) as f64
            } else if t < 2 {
                1.2e308
            } else {
                -1.2e308
            }
        });
        let cfg_huge = CscvConfig {
            n_blocks: 4,
            metric: CscvMetric::Mean,
            max_combinations: None,
            oos_threshold: 0.0,
            seed: 42,
        };
        let res_huge = cscv_overfitting_test(huge.as_ref(), &cfg_huge).expect("huge finite mean");
        assert_eq!(res_huge.n_combinations, 6);
        assert!(res_huge.p_overfit.is_finite());
        assert!(res_huge.degradation_slope.is_finite());
        assert!(res_huge.degradation_intercept.is_finite());
        assert!(res_huge.selected_is_scores.iter().all(|v| v.is_finite()));
        assert!(res_huge.selected_oos_scores.iter().all(|v| v.is_finite()));
        // On split J={0,1} -> col 1 IS=+1.2e308, OOS=-1.2e308 (< 3.5 -> overfit & < 0);
        // on J={2,3} -> col 0 IS=3.5, OOS=1.5 (< +1.2e308 -> overfit, but >= 0);
        // on the 4 mixed splits -> col 0 IS/OOS in {2.0, 2.5, 3.0} > 0.0 (not overfit).
        // Thus 2 of 6 splits overfit (p_overfit = 1/3) and 1 of 6 has OOS < 0.
        assert!((res_huge.p_overfit - (1.0 / 3.0)).abs() <= 1e-15);
        assert!((res_huge.prob_oos_below_threshold - (1.0 / 6.0)).abs() <= 1e-15);

        // Positive tiny oos_threshold (1e-100) under e_prescale = +1023: still finite and exact.
        let cfg_huge_tiny_tau = CscvConfig {
            oos_threshold: 1.0e-100,
            ..cfg_huge
        };
        let res_tiny_tau =
            cscv_overfitting_test(huge.as_ref(), &cfg_huge_tiny_tau).expect("huge tiny tau");
        assert!((res_tiny_tau.prob_oos_below_threshold - (1.0 / 6.0)).abs() <= 1e-15);
    }
}
