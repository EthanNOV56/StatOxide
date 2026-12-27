//! Survival prediction evaluation metrics:
//!
//! - $O(n \log n)$ exact tie-aware Harrell's concordance index ([`concordance_index`],
//!   [`concordance_index_details`]) backed by a Fenwick / Binary Indexed Tree.
//! - $O(n \log n)$ Uno et al. (2011) IPCW-weighted concordance index ([`uno_c_index`]).
//! - Graf et al. (1999) IPCW Brier score ([`ipcw_brier_score`]) and trapezoidal Integrated Brier
//!   Score ([`integrated_brier_score`]).
//! - Hung–Chiang (2010) / Uno et al. (2007) IPCW cumulative/dynamic time-dependent ROC-AUC
//!   ([`time_dependent_auc`]).

use serde::{Deserialize, Serialize};
use so_core::{
    SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive,
    validate_probability,
};
use so_linalg::{MatRef, validate_finite_mat};
use so_special::NeumaierSum;

use crate::nonparametric::{KaplanMeier, KaplanMeierFit};
use crate::utils::{exact_pow2_scale, validate_durations};

/// Detailed pair counts and value returned by [`concordance_index_details`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConcordanceResult {
    /// Harrell's concordance index $(C + 0.5 T_{\text{risk}}) / N_{\text{comp}} \in [0, 1]$.
    pub c_index: f64,
    /// Number of strictly concordant comparable pairs.
    pub concordant: u64,
    /// Number of strictly discordant comparable pairs.
    pub discordant: u64,
    /// Number of comparable pairs with tied predicted scores (weighted by `0.5`).
    pub tied_risk: u64,
    /// Total number of permissible (comparable) pairs.
    pub comparable: u64,
}

/// 1-based Fenwick / Binary Indexed Tree maintaining exact integer frequency prefix sums.
struct FenwickTree {
    tree: Vec<u64>,
    counts: Vec<u64>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0; size + 1],
            counts: vec![0; size + 1],
        }
    }

    fn increment(&mut self, mut idx: usize) {
        self.counts[idx] += 1;
        let len = self.tree.len();
        while idx < len {
            self.tree[idx] += 1;
            idx += idx.isolate_lowest_one();
        }
    }

    fn prefix_sum(&self, mut idx: usize) -> u64 {
        let mut sum = 0u64;
        while idx > 0 {
            sum += self.tree[idx];
            idx -= idx.isolate_lowest_one();
        }
        sum
    }

    #[inline]
    fn point_count(&self, idx: usize) -> u64 {
        self.counts[idx]
    }
}

/// 1-based Fenwick / Binary Indexed Tree maintaining `f64` weight prefix sums.
struct FenwickTreeF64 {
    tree: Vec<f64>,
    weights: Vec<f64>,
}

impl FenwickTreeF64 {
    fn new(size: usize) -> Self {
        Self {
            tree: vec![0.0; size + 1],
            weights: vec![0.0; size + 1],
        }
    }

    fn add(&mut self, mut idx: usize, w: f64) {
        self.weights[idx] += w;
        let len = self.tree.len();
        while idx < len {
            self.tree[idx] += w;
            idx += idx.isolate_lowest_one();
        }
    }

    fn prefix_sum(&self, mut idx: usize) -> f64 {
        let mut sum = 0.0;
        while idx > 0 {
            sum += self.tree[idx];
            idx -= idx.isolate_lowest_one();
        }
        sum
    }

    #[inline]
    fn point_weight(&self, idx: usize) -> f64 {
        self.weights[idx]
    }
}

/// Canonicalize IEEE-754 negative zero (`-0.0`) to `+0.0` so `f64::total_cmp` agrees with `==`.
#[inline]
fn canonicalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

/// Coordinate-compress finite values into 1-based sorted ranks `1..=n_unique`.
fn compress_scores(scores: &[f64]) -> (Vec<usize>, usize) {
    let mut unique: Vec<f64> = scores.iter().map(|&s| canonicalize_zero(s)).collect();
    unique.sort_by(f64::total_cmp);
    unique.dedup();
    let n_unique = unique.len();
    let ranks: Vec<usize> = scores
        .iter()
        .map(|&s| {
            let sc = canonicalize_zero(s);
            unique.partition_point(|u| u.total_cmp(&sc).is_lt()) + 1
        })
        .collect();
    (ranks, n_unique)
}

/// Compute Harrell's concordance index ($C$-index) with exact tie counts in $O(n \log n)$ time.
///
/// Follows the `lifelines` / Harrell survival-score convention: **higher `predicted_scores`
/// indicate longer predicted survival** (e.g., predicted median survival time or negative Cox
/// linear predictor $-\eta_i$).
///
/// Permissible (comparable) pairs $(i, j)$ satisfy either:
/// - $T_i < T_j$ and $E_i = \text{true}$, or
/// - $T_i = T_j$ and $E_i = \text{true}$ and $E_j = \text{false}$ (tied event vs. censored).
///
/// # Errors
///
/// Returns [`SoError`] on invalid/mismatched inputs or if zero comparable pairs exist.
pub fn concordance_index_details(
    durations: &[f64],
    events: &[bool],
    predicted_scores: &[f64],
) -> SoResult<ConcordanceResult> {
    validate_durations("durations", durations, false)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    if predicted_scores.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "predicted_scores".to_owned(),
            expected: n,
            actual: predicted_scores.len(),
        });
    }
    validate_finite_slice("predicted_scores", predicted_scores)?;

    let (ranks, n_unique) = compress_scores(predicted_scores);
    let mut order: Vec<usize> = (0..n).collect();
    // Sort descending by duration; within equal times put censored before events.
    order.sort_by(|&a, &b| {
        canonicalize_zero(durations[b])
            .total_cmp(&canonicalize_zero(durations[a]))
            .then_with(|| events[a].cmp(&events[b]))
    });

    let mut bit = FenwickTree::new(n_unique);
    let mut total_in_tree = 0u64;
    let mut concordant = 0u64;
    let mut discordant = 0u64;
    let mut tied_risk = 0u64;
    let mut comparable = 0u64;

    let mut pos = 0usize;
    while pos < n {
        let t = durations[order[pos]];
        let block_start = pos;
        while pos < n && durations[order[pos]] == t {
            pos += 1;
        }
        let block = &order[block_start..pos];

        // 1. Insert censored subjects at time t first (comparable with events at t).
        for &j in block {
            if !events[j] {
                bit.increment(ranks[j]);
                total_in_tree += 1;
            }
        }

        // 2. Query each event subject i at time t against all j in tree (T_j > t or censored at t).
        for &i in block {
            if events[i] {
                let r = ranks[i];
                let less = bit.prefix_sum(r - 1);
                let eq = bit.point_count(r);
                let greater = total_in_tree - less - eq;
                concordant += greater;
                tied_risk += eq;
                discordant += less;
                comparable += total_in_tree;
            }
        }

        // 3. Insert event subjects at time t so they serve as later controls for earlier events.
        for &i in block {
            if events[i] {
                bit.increment(ranks[i]);
                total_in_tree += 1;
            }
        }
    }

    if comparable == 0 {
        return Err(SoError::InsufficientObservations {
            context: "concordance_index (comparable pairs)".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    let c_index = (concordant as f64 + 0.5 * (tied_risk as f64)) / (comparable as f64);
    Ok(ConcordanceResult {
        c_index,
        concordant,
        discordant,
        tied_risk,
        comparable,
    })
}

/// Compute Harrell's concordance index ($C$-index) in $O(n \log n)$ time.
///
/// Higher `predicted_scores` represent longer predicted survival (matching
/// `lifelines.utils.concordance_index`). See [`concordance_index_details`] for full pair counts.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs or if zero comparable pairs exist.
pub fn concordance_index(
    durations: &[f64],
    events: &[bool],
    predicted_scores: &[f64],
) -> SoResult<f64> {
    Ok(concordance_index_details(durations, events, predicted_scores)?.c_index)
}

/// Compute weighted Harrell's concordance index in $O(n \log n)$ time over active rows
/// (`weights[i] > 0.0`) with pair weights $w_i w_j$.
///
/// Equilibrates active weights by an exact power of two so arbitrary weight scales (`1e120`)
/// never overflow $w_i w_j$ and dyadic rescaling (`8 * w`) is 0-ULP invariant. Matches
/// expanded row-replicated `concordance_index` identically under `Frequency` weights (since
/// tied events at time $t$ are queried before insertion into the Fenwick tree) and matches
/// R `survival::coxph(..., weights = w)$concordance` under `Analytic`/`Sampling` weights.
pub(crate) fn weighted_concordance_index(
    durations: &[f64],
    events: &[bool],
    predicted_scores: &[f64],
    weights: &[f64],
) -> SoResult<f64> {
    let n = durations.len();
    if events.len() != n || predicted_scores.len() != n || weights.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "weighted_concordance_index".to_owned(),
            expected: n,
            actual: weights.len(),
        });
    }
    let active: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    if active.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "weighted_concordance_index (active rows)".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let w_max = active.iter().map(|&i| weights[i]).fold(0.0_f64, f64::max);
    if !w_max.is_finite() || w_max <= 0.0 {
        return Err(SoError::InvalidInput(
            "weighted_concordance_index requires finite positive weights".to_owned(),
        ));
    }
    let w_scale = exact_pow2_scale(w_max);
    let act_scores: Vec<f64> = active.iter().map(|&i| predicted_scores[i]).collect();
    validate_finite_slice("predicted_scores", &act_scores)?;
    let (ranks, n_unique) = compress_scores(&act_scores);

    let m = active.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        canonicalize_zero(durations[active[b]])
            .total_cmp(&canonicalize_zero(durations[active[a]]))
            .then_with(|| events[active[a]].cmp(&events[active[b]]))
    });

    let mut bit = FenwickTreeF64::new(n_unique);
    let mut total_in_tree = 0.0_f64;
    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();

    let mut pos = 0usize;
    while pos < m {
        let t = durations[active[order[pos]]];
        let block_start = pos;
        while pos < m && durations[active[order[pos]]] == t {
            pos += 1;
        }
        let block = &order[block_start..pos];

        // 1. Insert censored subjects at time t first (comparable with events at t).
        for &loc in block {
            let orig = active[loc];
            if !events[orig] {
                let wj = weights[orig] / w_scale;
                bit.add(ranks[loc], wj);
                total_in_tree += wj;
            }
        }

        // 2. Query each event subject i at time t against all j in tree (T_j > t or censored at t).
        for &loc in block {
            let orig = active[loc];
            if events[orig] {
                let wi = weights[orig] / w_scale;
                let r = ranks[loc];
                let less = bit.prefix_sum(r - 1);
                let eq = bit.point_weight(r);
                let greater = (total_in_tree - less - eq).max(0.0);
                num.add(wi * (greater + 0.5 * eq));
                den.add(wi * total_in_tree);
            }
        }

        // 3. Insert event subjects at time t for strictly earlier event comparisons.
        for &loc in block {
            let orig = active[loc];
            if events[orig] {
                let wi = weights[orig] / w_scale;
                bit.add(ranks[loc], wi);
                total_in_tree += wi;
            }
        }
    }

    let denom = den.sum();
    if denom <= 0.0 || !denom.is_finite() {
        return Err(SoError::InsufficientObservations {
            context: "weighted_concordance_index (comparable pairs)".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok((num.sum() / denom).clamp(0.0, 1.0))
}

/// Fit the censoring distribution Kaplan–Meier curve $\hat{G}(t) = \hat{P}(C > t)$ on training data.
pub(crate) fn fit_censoring_km(durations: &[f64], events: &[bool]) -> SoResult<KaplanMeierFit> {
    let censor_events: Vec<bool> = events.iter().map(|&e| !e).collect();
    KaplanMeier::fit(durations, &censor_events, None, 0.05)
}

/// Compute Uno et al. (2011) IPCW-weighted concordance index $\hat{C}_\tau^{\mathrm{Uno}}$
/// in $O(n \log n)$ time.
///
/// Follows Uno et al. (2011) Eq. (2.4) and R `survC1`: **higher `risk_scores` indicate higher
/// risk (shorter survival)**, e.g., Cox linear predictor $\eta_i = x_i^\top \hat{\beta}$, and
/// comparable pairs require strictly ordered times $T_i < T_j$ with $E_i = \text{true}$ and
/// $T_i < \tau$ (weighted by $\hat{G}(T_i^-)^{-2}$). When uncensored (`tau = None`), this
/// reduces identically to Harrell's concordance index.
///
/// Censoring weights $\hat{G}(T_i^-)^{-2}$ are estimated via reverse Kaplan–Meier on
/// `(train_durations, train_events)`. When `tau` is `Some(t)`, only events with $T_i < \tau$
/// contribute; when `tau` is `None`, all test events with positive censoring survival
/// $\hat{G}(T_i^-) > 0$ contribute.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, mismatched dimensions, or zero weighted comparable pairs.
pub fn uno_c_index(
    train_durations: &[f64],
    train_events: &[bool],
    test_durations: &[f64],
    test_events: &[bool],
    risk_scores: &[f64],
    tau: Option<f64>,
) -> SoResult<f64> {
    validate_durations("train_durations", train_durations, false)?;
    if train_events.len() != train_durations.len() {
        return Err(SoError::DimensionMismatch {
            context: "train_events".to_owned(),
            expected: train_durations.len(),
            actual: train_events.len(),
        });
    }
    validate_durations("test_durations", test_durations, false)?;
    let n_test = test_durations.len();
    if test_events.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "test_events".to_owned(),
            expected: n_test,
            actual: test_events.len(),
        });
    }
    if risk_scores.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "risk_scores".to_owned(),
            expected: n_test,
            actual: risk_scores.len(),
        });
    }
    validate_finite_slice("risk_scores", risk_scores)?;
    if let Some(t_max) = tau {
        validate_positive("tau", t_max)?;
    }

    let g_km = fit_censoring_km(train_durations, train_events)?;

    let (ranks, n_unique) = compress_scores(risk_scores);
    let mut order: Vec<usize> = (0..n_test).collect();
    order.sort_by(|&a, &b| {
        canonicalize_zero(test_durations[b])
            .total_cmp(&canonicalize_zero(test_durations[a]))
            .then_with(|| test_events[a].cmp(&test_events[b]))
    });

    let mut bit = FenwickTree::new(n_unique);
    let mut total_in_tree = 0u64;
    let mut num = NeumaierSum::new();
    let mut den = NeumaierSum::new();

    let mut pos = 0usize;
    while pos < n_test {
        let t = test_durations[order[pos]];
        let block_start = pos;
        while pos < n_test && test_durations[order[pos]] == t {
            pos += 1;
        }
        let block = &order[block_start..pos];

        // Uno et al. (2011) Eq. (2.4): compare events at time t strictly against subjects
        // with T_j > t (currently in the tree before inserting block t).
        let within_tau = tau.is_none_or(|t_max| t < t_max);
        if within_tau && total_in_tree > 0 {
            let g_left = g_km.left_survival_at(t);
            if g_left > 1e-12 {
                let inv_g2 = 1.0 / (g_left * g_left);
                for &i in block {
                    if test_events[i] {
                        let r = ranks[i];
                        // Risk score convention: concordant when r_i > r_j (strictly lower rank in BIT).
                        let conc = bit.prefix_sum(r - 1);
                        let tied = bit.point_count(r);
                        num.add(inv_g2 * (conc as f64 + 0.5 * (tied as f64)));
                        den.add(inv_g2 * (total_in_tree as f64));
                    }
                }
            }
        }

        // Insert all subjects (censored and events) at time t for strictly earlier event comparisons.
        for &j in block {
            bit.increment(ranks[j]);
            total_in_tree += 1;
        }
    }

    let denom = den.sum();
    if denom <= 0.0 || !denom.is_finite() {
        return Err(SoError::InsufficientObservations {
            context: "uno_c_index (IPCW-weighted comparable pairs)".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    Ok((num.sum() / denom).clamp(0.0, 1.0))
}

fn ipcw_brier_at_time(
    g_km: &KaplanMeierFit,
    test_durations: &[f64],
    test_events: &[bool],
    survival_probs: &[f64],
    time: f64,
) -> SoResult<f64> {
    let g_t = g_km.survival_at(time);
    let mut acc = NeumaierSum::new();
    let n_test = test_durations.len();

    for i in 0..n_test {
        let t_i = test_durations[i];
        let s_i = survival_probs[i];
        if t_i <= time {
            if test_events[i] {
                let g_i = g_km.left_survival_at(t_i);
                if g_i <= 1e-12 {
                    return Err(SoError::InvalidInput(format!(
                        "censoring survival G(t^-) vanishes at test event time {t_i}"
                    )));
                }
                acc.add((s_i * s_i) / g_i);
            }
        } else {
            if g_t <= 1e-12 {
                return Err(SoError::InvalidInput(format!(
                    "censoring survival G(t) vanishes at evaluation time {time}"
                )));
            }
            let diff = 1.0 - s_i;
            acc.add((diff * diff) / g_t);
        }
    }

    Ok(acc.sum() / (n_test as f64))
}

/// Compute Graf et al. (1999) IPCW Brier score at evaluation horizon `time`:
///
/// $$\widehat{\mathrm{BS}}(t) = \frac{1}{n} \sum_{i=1}^n \left[
///   \frac{\mathbb{I}(T_i \le t, E_i = 1)}{\hat{G}(T_i^-)} \hat{S}(t \mid x_i)^2 +
///   \frac{\mathbb{I}(T_i > t)}{\hat{G}(t)} \bigl(1 - \hat{S}(t \mid x_i)\bigr)^2
/// \right]$$
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid, probabilities lie outside $[0, 1]$, or
/// censoring survival $\hat{G}$ vanishes at a required evaluation time.
pub fn ipcw_brier_score(
    train_durations: &[f64],
    train_events: &[bool],
    test_durations: &[f64],
    test_events: &[bool],
    survival_probs: &[f64],
    time: f64,
) -> SoResult<f64> {
    validate_durations("train_durations", train_durations, false)?;
    if train_events.len() != train_durations.len() {
        return Err(SoError::DimensionMismatch {
            context: "train_events".to_owned(),
            expected: train_durations.len(),
            actual: train_events.len(),
        });
    }
    validate_durations("test_durations", test_durations, false)?;
    let n_test = test_durations.len();
    if test_events.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "test_events".to_owned(),
            expected: n_test,
            actual: test_events.len(),
        });
    }
    if survival_probs.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "survival_probs".to_owned(),
            expected: n_test,
            actual: survival_probs.len(),
        });
    }
    for (idx, &p) in survival_probs.iter().enumerate() {
        validate_probability(&format!("survival_probs[{idx}]"), p)?;
    }
    validate_positive("time", time)?;

    let g_km = fit_censoring_km(train_durations, train_events)?;
    ipcw_brier_at_time(&g_km, test_durations, test_events, survival_probs, time)
}

/// Compute Graf et al. (1999) Integrated Brier Score (IBS) over strictly increasing `times`
/// via the trapezoidal rule:
///
/// $$\mathrm{IBS} = \frac{1}{t_M - t_1} \int_{t_1}^{t_M} \widehat{\mathrm{BS}}(t)\,dt.$$
///
/// `survival_probs` has shape `(test_durations.len(), times.len())`, where entry `(i, m)` is
/// $\hat{S}(t_m \mid x_i) \in [0, 1]$.
///
/// # Errors
///
/// Returns [`SoError`] if dimensions mismatch, `times` has fewer than 2 strictly increasing
/// positive points, any survival probability lies outside $[0, 1]$, or $\hat{G}$ vanishes.
pub fn integrated_brier_score(
    train_durations: &[f64],
    train_events: &[bool],
    test_durations: &[f64],
    test_events: &[bool],
    survival_probs: MatRef<'_, f64>,
    times: &[f64],
) -> SoResult<f64> {
    validate_durations("train_durations", train_durations, false)?;
    if train_events.len() != train_durations.len() {
        return Err(SoError::DimensionMismatch {
            context: "train_events".to_owned(),
            expected: train_durations.len(),
            actual: train_events.len(),
        });
    }
    validate_durations("test_durations", test_durations, false)?;
    let n_test = test_durations.len();
    if test_events.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "test_events".to_owned(),
            expected: n_test,
            actual: test_events.len(),
        });
    }
    validate_non_empty("times", times)?;
    if times.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "integrated_brier_score times".to_owned(),
            required: 2,
            actual: times.len(),
        });
    }
    validate_finite_slice("times", times)?;
    validate_positive("times[0]", times[0])?;
    for w in times.windows(2) {
        if w[1] <= w[0] {
            return Err(SoError::InvalidInput(format!(
                "integrated_brier_score requires strictly increasing times, got {} followed by {}",
                w[0], w[1]
            )));
        }
    }
    if survival_probs.nrows() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "survival_probs rows".to_owned(),
            expected: n_test,
            actual: survival_probs.nrows(),
        });
    }
    if survival_probs.ncols() != times.len() {
        return Err(SoError::DimensionMismatch {
            context: "survival_probs cols".to_owned(),
            expected: times.len(),
            actual: survival_probs.ncols(),
        });
    }
    validate_finite_mat("survival_probs", survival_probs)?;

    let g_km = fit_censoring_km(train_durations, train_events)?;
    let m = times.len();
    let mut bs_vals = Vec::with_capacity(m);
    let mut col_buf = vec![0.0_f64; n_test];

    for (k, &t_k) in times.iter().enumerate() {
        for (i, slot) in col_buf.iter_mut().enumerate() {
            let p = survival_probs[(i, k)];
            validate_probability("survival_probs", p)?;
            *slot = p;
        }
        bs_vals.push(ipcw_brier_at_time(
            &g_km,
            test_durations,
            test_events,
            &col_buf,
            t_k,
        )?);
    }

    let mut integral = NeumaierSum::new();
    for k in 0..(m - 1) {
        let dt = times[k + 1] - times[k];
        integral.add(0.5 * dt * (bs_vals[k] + bs_vals[k + 1]));
    }
    let span = times[m - 1] - times[0];
    Ok(integral.sum() / span)
}

/// Compute Hung–Chiang (2010) / Uno et al. (2007) IPCW cumulative/dynamic time-dependent ROC-AUC
/// at evaluation horizon `time` in $O(n \log n)$ time.
///
/// Higher `risk_scores` predict higher risk of experiencing the event by `time`
/// (cases: $T_i \le t \land E_i = 1$ with IPCW weight $\hat{G}(T_i^-)^{-1}$; controls: $T_j > t$).
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid, censoring survival vanishes at a case time,
/// or either cases or controls are empty at horizon `time`.
pub fn time_dependent_auc(
    train_durations: &[f64],
    train_events: &[bool],
    test_durations: &[f64],
    test_events: &[bool],
    risk_scores: &[f64],
    time: f64,
) -> SoResult<f64> {
    validate_durations("train_durations", train_durations, false)?;
    if train_events.len() != train_durations.len() {
        return Err(SoError::DimensionMismatch {
            context: "train_events".to_owned(),
            expected: train_durations.len(),
            actual: train_events.len(),
        });
    }
    validate_durations("test_durations", test_durations, false)?;
    let n_test = test_durations.len();
    if test_events.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "test_events".to_owned(),
            expected: n_test,
            actual: test_events.len(),
        });
    }
    if risk_scores.len() != n_test {
        return Err(SoError::DimensionMismatch {
            context: "risk_scores".to_owned(),
            expected: n_test,
            actual: risk_scores.len(),
        });
    }
    validate_finite_slice("risk_scores", risk_scores)?;
    validate_positive("time", time)?;

    let g_km = fit_censoring_km(train_durations, train_events)?;
    let mut cases: Vec<(f64, f64)> = Vec::new();
    let mut controls: Vec<f64> = Vec::new();

    for i in 0..n_test {
        let t_i = test_durations[i];
        if t_i <= time {
            if test_events[i] {
                let g_i = g_km.left_survival_at(t_i);
                if g_i <= 1e-12 {
                    return Err(SoError::InvalidInput(format!(
                        "censoring survival G(t^-) vanishes at case time {t_i}"
                    )));
                }
                cases.push((canonicalize_zero(risk_scores[i]), 1.0 / g_i));
            }
        } else {
            controls.push(canonicalize_zero(risk_scores[i]));
        }
    }

    if cases.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "time_dependent_auc (cases at horizon)".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if controls.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "time_dependent_auc (controls at horizon)".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    controls.sort_by(f64::total_cmp);
    let n_ctrl = controls.len() as f64;
    let mut num = NeumaierSum::new();
    let mut weight_sum = NeumaierSum::new();

    for &(r_case, w_case) in &cases {
        let less = controls.partition_point(|&rc| rc.total_cmp(&r_case).is_lt());
        let leq = controls.partition_point(|&rc| rc.total_cmp(&r_case).is_le());
        let tied = leq - less;
        num.add(w_case * ((less as f64) + 0.5 * (tied as f64)));
        weight_sum.add(w_case);
    }

    Ok((num.sum() / (weight_sum.sum() * n_ctrl)).clamp(0.0, 1.0))
}
