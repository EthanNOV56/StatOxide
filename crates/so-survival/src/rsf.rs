//! Self-contained Random Survival Forests ([`RandomSurvivalForest`], Ishwaran et al. 2008).
//!
//! Provides `randomForestSRC` and `scikit-survival` parity built strictly on StatOxide
//! kernel crates (`so-core`, `so-linalg`, `rayon`) with `#![forbid(unsafe_code)]`:
//!
//! - Global event-time compression and root-level column pre-sorting for $O(n_{\mathcal{N}})$
//!   linear-time node partitioning without per-node sorting.
//! - Deterministic parallel tree construction via `SoRng::split_streams` (bit-identical
//!   ensembles across thread counts).
//! - Exact hypergeometric [`RsfSplitRule::LogRank`] splitting (with $Y_k \le 1$ boundary
//!   guard) and exact $O(n_{\mathcal{N}})$ [`RsfSplitRule::LogRankScore`] splitting
//!   (Hothorn & Lausen 2003).
//! - Terminal leaf Nelson–Aalen cumulative hazard $\hat{H}_h(\tau_m)$, Kaplan–Meier
//!   survival $\hat{S}_h(\tau_m)$, and cached scalar leaf mortality $M_h$.
//! - Out-of-bag (OOB) Harrell concordance index via $O(n \log n)$ Fenwick tree and
//!   $O(1)$-leaf scalar Ishwaran–Kogalur permutation variable importance (VIMP).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, Predictable, SoError, SoResult, SoRng, validate_non_empty};
use so_linalg::{Mat, MatRef, validate_finite_mat};

use crate::metrics::concordance_index;
use crate::utils::validate_design_survival;

/// Splitting criterion for [`RandomSurvivalForest`] nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RsfSplitRule {
    /// Exact two-sample hypergeometric log-rank test statistic (Ishwaran et al. 2008 Eq. 2).
    #[default]
    LogRank,
    /// Standardized node-local log-rank score statistic (Hothorn & Lausen 2003; $O(n_{\mathcal{N}})$).
    LogRankScore,
}

/// Resampling scheme used to draw each tree's in-bag training sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RsfSampleMode {
    /// Sample $n$ observations with replacement (bootstrap; integer multiplicity weights).
    Bootstrap,
    /// Sample $\max(2, \lfloor \text{fraction} \cdot n \rfloor)$ observations without replacement
    /// (default `0.632` matching `randomForestSRC` `samptype = "swor"`).
    Subsample {
        /// Subsampling fraction strictly in $(0, 1)$.
        fraction: f64,
    },
}

impl Default for RsfSampleMode {
    fn default() -> Self {
        Self::Subsample { fraction: 0.632 }
    }
}

/// Candidate cutpoint search strategy along each candidate feature at an internal node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RsfSplitSearch {
    /// Exhaustively evaluate every distinct valid split point.
    Exact,
    /// Evaluate up to `n_split` uniformly sampled valid split points (matching `randomForestSRC` `nsplit`).
    Random {
        /// Maximum number of random candidate cutpoints per feature.
        n_split: usize,
    },
    /// Evaluate up to `n_split` evenly spaced quantile split points (default `n_split = 32`).
    Quantile {
        /// Maximum number of quantile candidate cutpoints per feature.
        n_split: usize,
    },
}

impl Default for RsfSplitSearch {
    fn default() -> Self {
        Self::Quantile { n_split: 32 }
    }
}

/// Configuration for [`RandomSurvivalForest::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RsfConfig {
    /// Number of survival trees in the ensemble (default `100`).
    pub n_trees: usize,
    /// Optional maximum tree depth (`None` for unlimited depth).
    pub max_depth: Option<usize>,
    /// Minimum in-bag sample weight required in each terminal leaf (default `15`).
    pub min_node_size: usize,
    /// Minimum in-bag event count required to attempt splitting a node (default `2`).
    pub min_events: usize,
    /// Minimum in-bag event count required in each child node (default `1`).
    pub min_child_events: usize,
    /// Number of candidate features sampled at each node (`None` defaults to $\lceil \sqrt{p} \rceil$).
    pub mtry: Option<usize>,
    /// Node splitting criterion (default [`RsfSplitRule::LogRank`]).
    pub split_rule: RsfSplitRule,
    /// Candidate split cutpoint search strategy (default `Quantile { n_split: 32 }`).
    pub split_search: RsfSplitSearch,
    /// Tree resampling mode (default `Subsample { fraction: 0.632 }`).
    pub sample_mode: RsfSampleMode,
    /// Deterministic PRNG seed for tree streams and VIMP permutations (default `42`).
    pub seed: u64,
    /// Whether to compute OOB Ishwaran–Kogalur permutation VIMP during `fit` (default `false`).
    pub compute_vimp: bool,
}

impl Default for RsfConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_depth: None,
            min_node_size: 15,
            min_events: 2,
            min_child_events: 1,
            mtry: None,
            split_rule: RsfSplitRule::LogRank,
            split_search: RsfSplitSearch::default(),
            sample_mode: RsfSampleMode::default(),
            seed: 42,
            compute_vimp: false,
        }
    }
}

impl RsfConfig {
    /// Validate configuration parameters against dataset feature count `p`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid settings.
    pub fn validate(&self, p: usize) -> SoResult<()> {
        if self.n_trees == 0 {
            return Err(SoError::InvalidInput(
                "RsfConfig::n_trees must be at least 1".to_owned(),
            ));
        }
        if self.min_node_size == 0 {
            return Err(SoError::InvalidInput(
                "RsfConfig::min_node_size must be at least 1".to_owned(),
            ));
        }
        if let Some(mtry) = self.mtry
            && (mtry == 0 || mtry > p)
        {
            return Err(SoError::InvalidInput(format!(
                "RsfConfig::mtry must lie in 1..={p}, got {mtry}"
            )));
        }
        match self.split_search {
            RsfSplitSearch::Exact => {}
            RsfSplitSearch::Random { n_split } | RsfSplitSearch::Quantile { n_split } => {
                if n_split == 0 {
                    return Err(SoError::InvalidInput(
                        "RsfSplitSearch::n_split must be at least 1".to_owned(),
                    ));
                }
            }
        }
        match self.sample_mode {
            RsfSampleMode::Bootstrap => {}
            RsfSampleMode::Subsample { fraction } => {
                if !fraction.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "RsfSampleMode::Subsample::fraction".to_owned(),
                        index: 0,
                    });
                }
                if fraction <= 0.0 || fraction >= 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "RsfSampleMode::Subsample fraction must lie strictly in (0, 1), got {fraction}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Fluent builder for [`RsfConfig`].
#[derive(Debug, Clone, Default)]
pub struct RsfConfigBuilder {
    config: RsfConfig,
}

impl RsfConfigBuilder {
    /// Set the number of trees in the forest.
    #[must_use]
    pub fn with_n_trees(mut self, n_trees: usize) -> Self {
        self.config.n_trees = n_trees;
        self
    }

    /// Set an explicit maximum depth limit for each tree.
    #[must_use]
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.config.max_depth = Some(max_depth);
        self
    }

    /// Set the minimum in-bag weight required per terminal node.
    #[must_use]
    pub fn with_min_node_size(mut self, min_node_size: usize) -> Self {
        self.config.min_node_size = min_node_size;
        self
    }

    /// Set the minimum in-bag events required to split a node.
    #[must_use]
    pub fn with_min_events(mut self, min_events: usize) -> Self {
        self.config.min_events = min_events;
        self
    }

    /// Set the minimum in-bag events required in each child node.
    #[must_use]
    pub fn with_min_child_events(mut self, min_child_events: usize) -> Self {
        self.config.min_child_events = min_child_events;
        self
    }

    /// Set the number of candidate features considered at each split.
    #[must_use]
    pub fn with_mtry(mut self, mtry: usize) -> Self {
        self.config.mtry = Some(mtry);
        self
    }

    /// Set the node splitting rule (`LogRank` or `LogRankScore`).
    #[must_use]
    pub fn with_split_rule(mut self, split_rule: RsfSplitRule) -> Self {
        self.config.split_rule = split_rule;
        self
    }

    /// Set the cutpoint search strategy (`Exact`, `Random`, or `Quantile`).
    #[must_use]
    pub fn with_split_search(mut self, split_search: RsfSplitSearch) -> Self {
        self.config.split_search = split_search;
        self
    }

    /// Set the resampling mode (`Bootstrap` or `Subsample`).
    #[must_use]
    pub fn with_sample_mode(mut self, sample_mode: RsfSampleMode) -> Self {
        self.config.sample_mode = sample_mode;
        self
    }

    /// Set the deterministic PRNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Toggle automatic OOB permutation VIMP computation during `fit`.
    #[must_use]
    pub fn with_compute_vimp(mut self, compute_vimp: bool) -> Self {
        self.config.compute_vimp = compute_vimp;
        self
    }
}

impl ConfigBuilder for RsfConfigBuilder {
    type Config = RsfConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate(usize::MAX)?;
        Ok(self.config)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum RsfNode {
    Split {
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    },
    Leaf {
        chf: Vec<f64>,
        surv: Vec<f64>,
        mortality: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RsfTree {
    nodes: Vec<RsfNode>,
    oob_indices: Vec<u32>,
}

impl RsfTree {
    #[inline]
    fn route_row(&self, x: MatRef<'_, f64>, row: usize) -> usize {
        let mut idx = 0usize;
        while let RsfNode::Split {
            feature,
            threshold,
            left,
            right,
        } = self.nodes[idx]
        {
            idx = if x[(row, feature)] <= threshold {
                left
            } else {
                right
            };
        }
        idx
    }

    #[inline]
    fn route_row_permuted(
        &self,
        x: MatRef<'_, f64>,
        row: usize,
        perm_feature: usize,
        perm_value: f64,
    ) -> usize {
        let mut idx = 0usize;
        while let RsfNode::Split {
            feature,
            threshold,
            left,
            right,
        } = self.nodes[idx]
        {
            let val = if feature == perm_feature {
                perm_value
            } else {
                x[(row, feature)]
            };
            idx = if val <= threshold { left } else { right };
        }
        idx
    }

    #[inline]
    fn leaf_mortality(&self, leaf_idx: usize) -> f64 {
        match &self.nodes[leaf_idx] {
            RsfNode::Leaf { mortality, .. } => *mortality,
            RsfNode::Split { .. } => 0.0,
        }
    }

    #[inline]
    fn leaf_chf(&self, leaf_idx: usize) -> &[f64] {
        match &self.nodes[leaf_idx] {
            RsfNode::Leaf { chf, .. } => chf,
            RsfNode::Split { .. } => &[],
        }
    }

    #[inline]
    fn leaf_surv(&self, leaf_idx: usize) -> &[f64] {
        match &self.nodes[leaf_idx] {
            RsfNode::Leaf { surv, .. } => surv,
            RsfNode::Split { .. } => &[],
        }
    }
}

/// Fitted Random Survival Forest ensemble (Ishwaran et al. 2008).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomSurvivalForest {
    trees: Vec<RsfTree>,
    /// Strictly increasing unique training event times $\tau_1 < \dots < \tau_M$.
    pub event_times: Vec<f64>,
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of features $p$.
    pub n_features: usize,
    /// Number of trees $B$.
    pub n_trees: usize,
    /// Configuration used to fit this forest.
    pub config: RsfConfig,
    /// OOB ensemble mortality $M_i^{\text{OOB}}$ per training observation (`f64::NAN` if never OOB).
    pub oob_mortality: Vec<f64>,
    /// Out-of-bag Harrell's concordance index (`None` if no comparable OOB pairs exist).
    pub oob_c_index: Option<f64>,
    /// Out-of-bag prediction error $1 - C_{\text{OOB}}$ (`None` if `oob_c_index` is `None`).
    pub oob_error: Option<f64>,
    /// Optional Ishwaran–Kogalur permutation variable importance per feature (populated when
    /// `config.compute_vimp == true`).
    pub vimp: Option<Vec<f64>>,
}

struct GlobalSurvData {
    event_times: Vec<f64>,
    risk_end: Vec<u32>,
    event_idx: Vec<u32>,
    sorted_cols: Vec<Vec<u32>>,
}

struct SplitCandidate {
    feature: usize,
    threshold: f64,
    score: f64,
}

/// Reusable scratch buffers owned per tree to avoid inner-loop allocations.
struct TreeScratch {
    local_ev_indices: Vec<u32>,
    d_tot: Vec<f64>,
    y_diff_tot: Vec<f64>,
    y_tot: Vec<f64>,
    d_left: Vec<f64>,
    y_diff_left: Vec<f64>,
    h_node: Vec<f64>,
    scores_a: Vec<f64>,
    local_risk_end: Vec<u32>,
    local_event_idx: Vec<u32>,
    valid_cut_positions: Vec<usize>,
    selected_positions: Vec<usize>,
    feat_pool: Vec<usize>,
    go_left: Vec<u8>,
    leaf_d: Vec<f64>,
    leaf_y_diff: Vec<f64>,
}

impl TreeScratch {
    fn new(n: usize, p: usize, m: usize) -> Self {
        Self {
            local_ev_indices: Vec::with_capacity(m.min(n)),
            d_tot: Vec::new(),
            y_diff_tot: Vec::new(),
            y_tot: Vec::new(),
            d_left: Vec::new(),
            y_diff_left: Vec::new(),
            h_node: Vec::new(),
            scores_a: vec![0.0; n],
            local_risk_end: vec![0; n],
            local_event_idx: vec![u32::MAX; n],
            valid_cut_positions: Vec::with_capacity(n),
            selected_positions: Vec::with_capacity(64),
            feat_pool: (0..p).collect(),
            go_left: vec![0; n],
            leaf_d: vec![0.0; m],
            leaf_y_diff: vec![0.0; m + 1],
        }
    }
}

fn prepare_global_data(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
) -> SoResult<GlobalSurvData> {
    let n = x.nrows();
    let p = x.ncols();

    let mut event_times: Vec<f64> = durations
        .iter()
        .zip(events.iter())
        .filter_map(|(&t, &ev)| ev.then_some(if t == 0.0 { 0.0 } else { t }))
        .collect();
    if event_times.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "RandomSurvivalForest::fit (observed events)".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    event_times.sort_by(f64::total_cmp);
    event_times.dedup();

    let mut risk_end = Vec::with_capacity(n);
    let mut event_idx = Vec::with_capacity(n);
    for i in 0..n {
        let t = if durations[i] == 0.0 {
            0.0
        } else {
            durations[i]
        };
        let r = event_times.partition_point(|&tau| tau.total_cmp(&t).is_le());
        risk_end.push(r as u32);
        if events[i] {
            event_idx.push((r - 1) as u32);
        } else {
            event_idx.push(u32::MAX);
        }
    }

    // Pre-sort feature columns once at the root in O(p n log n).
    let sorted_cols: Vec<Vec<u32>> = (0..p)
        .into_par_iter()
        .map(|j| {
            let mut order: Vec<u32> = (0..n).map(|i| i as u32).collect();
            order.sort_by(|&a, &b| {
                let va = x[(a as usize, j)];
                let vb = x[(b as usize, j)];
                va.total_cmp(&vb).then_with(|| a.cmp(&b))
            });
            order
        })
        .collect();

    Ok(GlobalSurvData {
        event_times,
        risk_end,
        event_idx,
        sorted_cols,
    })
}

fn make_leaf(
    rows: &[u32],
    counts: &[u32],
    global: &GlobalSurvData,
    scratch: &mut TreeScratch,
) -> RsfNode {
    let m = global.event_times.len();
    scratch.leaf_d.fill(0.0);
    scratch.leaf_y_diff.fill(0.0);

    for &r_u32 in rows {
        let i = r_u32 as usize;
        let c = f64::from(counts[i]);
        let r_end = global.risk_end[i] as usize;
        scratch.leaf_y_diff[r_end] += c;
        let e_idx = global.event_idx[i];
        if e_idx != u32::MAX {
            scratch.leaf_d[e_idx as usize] += c;
        }
    }

    let mut chf = vec![0.0_f64; m];
    let mut surv = vec![1.0_f64; m];
    let mut at_risk = vec![0.0_f64; m];
    let mut acc_y = 0.0_f64;
    for k in (0..m).rev() {
        acc_y += scratch.leaf_y_diff[k + 1];
        at_risk[k] = acc_y;
    }

    let mut cum_h = 0.0_f64;
    let mut cur_s = 1.0_f64;
    let mut mortality = 0.0_f64;
    for k in 0..m {
        let yk = at_risk[k];
        if yk > 0.0 {
            let dk = scratch.leaf_d[k];
            if dk > 0.0 {
                let inc = dk / yk;
                cum_h += inc;
                cur_s *= (1.0 - inc).max(0.0);
            }
        }
        chf[k] = cum_h;
        surv[k] = cur_s;
        mortality += cum_h;
    }

    RsfNode::Leaf {
        chf,
        surv,
        mortality,
    }
}

/// Evaluate candidate splits for a single feature `feat` under `RsfSplitRule::LogRank`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal hot-path survival node splitter passing preallocated scratch buffers"
)]
fn evaluate_feature_logrank(
    feat: usize,
    col_rows: &[u32],
    x: MatRef<'_, f64>,
    counts: &[u32],
    global: &GlobalSurvData,
    n_node: usize,
    d_node: usize,
    k_local: usize,
    cfg: &RsfConfig,
    rng: &mut SoRng,
    scratch: &mut TreeScratch,
) -> Option<SplitCandidate> {
    let n_rows = col_rows.len();
    if n_rows < 2 {
        return None;
    }

    // Collect valid split indices (after position `pos` where x[pos] < x[pos+1]
    // and both children satisfy min_node_size and min_child_events).
    scratch.valid_cut_positions.clear();
    let mut n_l = 0usize;
    let mut d_l = 0usize;
    for pos in 0..(n_rows - 1) {
        let i = col_rows[pos] as usize;
        let c = counts[i] as usize;
        n_l += c;
        if global.event_idx[i] != u32::MAX {
            d_l += c;
        }
        if n_l < cfg.min_node_size {
            continue;
        }
        let n_r = n_node - n_l;
        if n_r < cfg.min_node_size {
            break;
        }
        if cfg.min_child_events > 0 {
            let d_r = d_node - d_l;
            if d_l < cfg.min_child_events || d_r < cfg.min_child_events {
                continue;
            }
        }
        let next_i = col_rows[pos + 1] as usize;
        if x[(i, feat)] < x[(next_i, feat)] {
            scratch.valid_cut_positions.push(pos);
        }
    }

    if scratch.valid_cut_positions.is_empty() {
        return None;
    }

    select_cut_positions(cfg.split_search, rng, scratch);

    scratch.d_left.resize(k_local, 0.0);
    scratch.d_left.fill(0.0);
    scratch.y_diff_left.resize(k_local + 1, 0.0);
    scratch.y_diff_left.fill(0.0);

    let mut best_score = 0.0_f64;
    let mut best_threshold = f64::NAN;
    let mut cursor = 0usize;

    for idx_sel in 0..scratch.selected_positions.len() {
        let cut_pos = scratch.selected_positions[idx_sel];
        while cursor <= cut_pos {
            let i = col_rows[cursor] as usize;
            let c = f64::from(counts[i]);
            let lr = scratch.local_risk_end[i] as usize;
            scratch.y_diff_left[lr] += c;
            let le = scratch.local_event_idx[i];
            if le != u32::MAX {
                scratch.d_left[le as usize] += c;
            }
            cursor += 1;
        }

        // Backward suffix sum for Y_{k,L} and exact Ishwaran Eq. (2) log-rank statistic.
        let mut y_kl = 0.0_f64;
        let mut num = 0.0_f64;
        let mut var = 0.0_f64;
        for k in (0..k_local).rev() {
            y_kl += scratch.y_diff_left[k + 1];
            let yk = scratch.y_tot[k];
            let dk = scratch.d_tot[k];
            // Exact boundary guard: skip Y_k <= 1 or d_k == 0 so (Y_k - 1)^-1 never yields 0/0.
            if yk > 1.0 && dk > 0.0 {
                let frac = y_kl / yk;
                num += scratch.d_left[k] - frac * dk;
                var += frac * (1.0 - frac) * ((yk - dk) / (yk - 1.0)) * dk;
            }
        }

        let score = if var > 1e-30 {
            let denom = var.sqrt();
            if denom > 1e-15 {
                (num / denom).abs()
            } else {
                0.0
            }
        } else {
            0.0
        };

        if score.is_finite() && score > best_score {
            let lo = x[(col_rows[cut_pos] as usize, feat)];
            let hi = x[(col_rows[cut_pos + 1] as usize, feat)];
            let mid = lo.midpoint(hi);
            best_score = score;
            best_threshold = if mid < hi { mid } else { lo };
        }
    }

    if best_score > 0.0 && best_threshold.is_finite() {
        Some(SplitCandidate {
            feature: feat,
            threshold: best_threshold,
            score: best_score,
        })
    } else {
        None
    }
}

/// Evaluate candidate splits for a single feature `feat` under `RsfSplitRule::LogRankScore`
/// in $O(n_{\mathcal{N}})$ time and $O(1)$ registers.
#[allow(
    clippy::too_many_arguments,
    reason = "internal hot-path survival node splitter passing preallocated scratch buffers"
)]
fn evaluate_feature_logrank_score(
    feat: usize,
    col_rows: &[u32],
    x: MatRef<'_, f64>,
    counts: &[u32],
    global: &GlobalSurvData,
    n_node: usize,
    d_node: usize,
    s_a_sq: f64,
    cfg: &RsfConfig,
    rng: &mut SoRng,
    scratch: &mut TreeScratch,
) -> Option<SplitCandidate> {
    let n_rows = col_rows.len();
    if n_rows < 2 || s_a_sq <= 1e-30 {
        return None;
    }

    let n_node_f = n_node as f64;
    let mut best_score = 0.0_f64;
    let mut best_threshold = f64::NAN;

    match cfg.split_search {
        RsfSplitSearch::Exact => {
            let mut n_l = 0usize;
            let mut d_l = 0usize;
            let mut a_l = 0.0_f64;
            for pos in 0..(n_rows - 1) {
                let i = col_rows[pos] as usize;
                let c = counts[i] as usize;
                n_l += c;
                if global.event_idx[i] != u32::MAX {
                    d_l += c;
                }
                a_l += (c as f64) * scratch.scores_a[i];
                if n_l < cfg.min_node_size {
                    continue;
                }
                let n_r = n_node - n_l;
                if n_r < cfg.min_node_size {
                    break;
                }
                if cfg.min_child_events > 0 {
                    let d_r = d_node - d_l;
                    if d_l < cfg.min_child_events || d_r < cfg.min_child_events {
                        continue;
                    }
                }
                let next_i = col_rows[pos + 1] as usize;
                let lo = x[(i, feat)];
                let hi = x[(next_i, feat)];
                if lo < hi {
                    let nl_f = n_l as f64;
                    let denom_sq = nl_f * (1.0 - nl_f / n_node_f) * s_a_sq;
                    if denom_sq > 1e-30 {
                        let score = (a_l / denom_sq.sqrt()).abs();
                        if score.is_finite() && score > best_score {
                            let mid = lo.midpoint(hi);
                            best_score = score;
                            best_threshold = if mid < hi { mid } else { lo };
                        }
                    }
                }
            }
        }
        RsfSplitSearch::Random { .. } | RsfSplitSearch::Quantile { .. } => {
            scratch.valid_cut_positions.clear();
            let mut n_l = 0usize;
            let mut d_l = 0usize;
            for pos in 0..(n_rows - 1) {
                let i = col_rows[pos] as usize;
                let c = counts[i] as usize;
                n_l += c;
                if global.event_idx[i] != u32::MAX {
                    d_l += c;
                }
                if n_l < cfg.min_node_size {
                    continue;
                }
                let n_r = n_node - n_l;
                if n_r < cfg.min_node_size {
                    break;
                }
                if cfg.min_child_events > 0 {
                    let d_r = d_node - d_l;
                    if d_l < cfg.min_child_events || d_r < cfg.min_child_events {
                        continue;
                    }
                }
                let next_i = col_rows[pos + 1] as usize;
                if x[(i, feat)] < x[(next_i, feat)] {
                    scratch.valid_cut_positions.push(pos);
                }
            }
            if scratch.valid_cut_positions.is_empty() {
                return None;
            }
            select_cut_positions(cfg.split_search, rng, scratch);

            let mut cursor = 0usize;
            let mut n_l_acc = 0usize;
            let mut a_l = 0.0_f64;
            for idx_sel in 0..scratch.selected_positions.len() {
                let cut_pos = scratch.selected_positions[idx_sel];
                while cursor <= cut_pos {
                    let i = col_rows[cursor] as usize;
                    let c = counts[i] as usize;
                    n_l_acc += c;
                    a_l += (c as f64) * scratch.scores_a[i];
                    cursor += 1;
                }
                let nl_f = n_l_acc as f64;
                let denom_sq = nl_f * (1.0 - nl_f / n_node_f) * s_a_sq;
                if denom_sq > 1e-30 {
                    let score = (a_l / denom_sq.sqrt()).abs();
                    if score.is_finite() && score > best_score {
                        let lo = x[(col_rows[cut_pos] as usize, feat)];
                        let hi = x[(col_rows[cut_pos + 1] as usize, feat)];
                        let mid = lo.midpoint(hi);
                        best_score = score;
                        best_threshold = if mid < hi { mid } else { lo };
                    }
                }
            }
        }
    }

    if best_score > 0.0 && best_threshold.is_finite() {
        Some(SplitCandidate {
            feature: feat,
            threshold: best_threshold,
            score: best_score,
        })
    } else {
        None
    }
}

fn select_cut_positions(search: RsfSplitSearch, rng: &mut SoRng, scratch: &mut TreeScratch) {
    scratch.selected_positions.clear();
    let total = scratch.valid_cut_positions.len();
    match search {
        RsfSplitSearch::Exact => {
            scratch
                .selected_positions
                .extend_from_slice(&scratch.valid_cut_positions);
        }
        RsfSplitSearch::Quantile { n_split } => {
            if total <= n_split {
                scratch
                    .selected_positions
                    .extend_from_slice(&scratch.valid_cut_positions);
            } else {
                for s in 0..n_split {
                    let idx = ((s + 1) * total) / (n_split + 1);
                    let pos = scratch.valid_cut_positions[idx.min(total - 1)];
                    if scratch.selected_positions.last().copied() != Some(pos) {
                        scratch.selected_positions.push(pos);
                    }
                }
            }
        }
        RsfSplitSearch::Random { n_split } => {
            if total <= n_split {
                scratch
                    .selected_positions
                    .extend_from_slice(&scratch.valid_cut_positions);
            } else if let Ok(picks) = rng.sample_indices_without_replacement(total, n_split) {
                for idx in picks {
                    scratch
                        .selected_positions
                        .push(scratch.valid_cut_positions[idx]);
                }
                scratch.selected_positions.sort_unstable();
                scratch.selected_positions.dedup();
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "recursive survival tree builder passing shared immutable context and scratch"
)]
fn build_node(
    node_cols: Vec<Vec<u32>>,
    depth: usize,
    x: MatRef<'_, f64>,
    counts: &[u32],
    global: &GlobalSurvData,
    cfg: &RsfConfig,
    mtry: usize,
    rng: &mut SoRng,
    scratch: &mut TreeScratch,
    nodes: &mut Vec<RsfNode>,
) -> usize {
    let rows = &node_cols[0];
    let mut n_node = 0usize;
    let mut d_node = 0usize;
    for &r_u32 in rows {
        let i = r_u32 as usize;
        let c = counts[i] as usize;
        n_node += c;
        if global.event_idx[i] != u32::MAX {
            d_node += c;
        }
    }

    let hit_depth = cfg.max_depth.is_some_and(|md| depth >= md);
    if hit_depth
        || n_node < 2 * cfg.min_node_size
        || d_node < cfg.min_events
        || (cfg.min_child_events > 0 && d_node < 2 * cfg.min_child_events)
    {
        let leaf = make_leaf(rows, counts, global, scratch);
        let id = nodes.len();
        nodes.push(leaf);
        return id;
    }

    // Node-local event-time compression once per node.
    scratch.local_ev_indices.clear();
    for &r_u32 in rows {
        let e = global.event_idx[r_u32 as usize];
        if e != u32::MAX {
            scratch.local_ev_indices.push(e);
        }
    }
    scratch.local_ev_indices.sort_unstable();
    scratch.local_ev_indices.dedup();
    let k_local = scratch.local_ev_indices.len();
    if k_local == 0 {
        let leaf = make_leaf(rows, counts, global, scratch);
        let id = nodes.len();
        nodes.push(leaf);
        return id;
    }

    scratch.d_tot.resize(k_local, 0.0);
    scratch.d_tot.fill(0.0);
    scratch.y_diff_tot.resize(k_local + 1, 0.0);
    scratch.y_diff_tot.fill(0.0);
    scratch.y_tot.resize(k_local, 0.0);

    for &r_u32 in rows {
        let i = r_u32 as usize;
        let c = f64::from(counts[i]);
        let g_risk = global.risk_end[i];
        let l_risk = scratch
            .local_ev_indices
            .partition_point(|&g_ev| g_ev < g_risk);
        scratch.local_risk_end[i] = l_risk as u32;
        scratch.y_diff_tot[l_risk] += c;

        let g_ev = global.event_idx[i];
        if g_ev != u32::MAX {
            let l_ev = scratch.local_ev_indices.partition_point(|&e| e < g_ev);
            scratch.local_event_idx[i] = l_ev as u32;
            scratch.d_tot[l_ev] += c;
        } else {
            scratch.local_event_idx[i] = u32::MAX;
        }
    }

    let mut acc_y = 0.0_f64;
    for k in (0..k_local).rev() {
        acc_y += scratch.y_diff_tot[k + 1];
        scratch.y_tot[k] = acc_y;
    }

    // For LogRankScore, precompute node-local Nelson-Aalen scores a_i once per node.
    let s_a_sq = if cfg.split_rule == RsfSplitRule::LogRankScore {
        scratch.h_node.resize(k_local, 0.0);
        let mut cum = 0.0_f64;
        for k in 0..k_local {
            if scratch.y_tot[k] > 0.0 {
                cum += scratch.d_tot[k] / scratch.y_tot[k];
            }
            scratch.h_node[k] = cum;
        }
        let mut sum_sq = 0.0_f64;
        for &r_u32 in rows {
            let i = r_u32 as usize;
            let lr = scratch.local_risk_end[i] as usize;
            let h_i = if lr == 0 { 0.0 } else { scratch.h_node[lr - 1] };
            let delta = if global.event_idx[i] != u32::MAX {
                1.0
            } else {
                0.0
            };
            let a_i = delta - h_i;
            scratch.scores_a[i] = a_i;
            sum_sq += f64::from(counts[i]) * a_i * a_i;
        }
        if n_node > 1 {
            sum_sq / ((n_node - 1) as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Partial Fisher-Yates sampling of `mtry` candidate features without replacement.
    let p = x.ncols();
    for slot in 0..mtry {
        if let Ok(offset) = rng.gen_range_usize(p - slot) {
            scratch.feat_pool.swap(slot, slot + offset);
        }
    }

    let mut best: Option<SplitCandidate> = None;
    for slot in 0..mtry {
        let feat = scratch.feat_pool[slot];
        let cand = match cfg.split_rule {
            RsfSplitRule::LogRank => evaluate_feature_logrank(
                feat,
                &node_cols[feat],
                x,
                counts,
                global,
                n_node,
                d_node,
                k_local,
                cfg,
                rng,
                scratch,
            ),
            RsfSplitRule::LogRankScore => evaluate_feature_logrank_score(
                feat,
                &node_cols[feat],
                x,
                counts,
                global,
                n_node,
                d_node,
                s_a_sq,
                cfg,
                rng,
                scratch,
            ),
        };
        if let Some(c) = cand {
            let replace = match &best {
                None => true,
                Some(b) => c.score > b.score || (c.score == b.score && c.feature < b.feature),
            };
            if replace {
                best = Some(c);
            }
        }
    }

    let Some(split) = best else {
        let leaf = make_leaf(rows, counts, global, scratch);
        let id = nodes.len();
        nodes.push(leaf);
        return id;
    };

    // Partition pre-sorted column index lists in O(p * n_node) linear time (zero sorting).
    let mut n_left_unique = 0usize;
    for &r_u32 in rows {
        let i = r_u32 as usize;
        if x[(i, split.feature)] <= split.threshold {
            scratch.go_left[i] = 1;
            n_left_unique += 1;
        } else {
            scratch.go_left[i] = 0;
        }
    }
    let n_right_unique = rows.len() - n_left_unique;
    if n_left_unique == 0 || n_right_unique == 0 {
        let leaf = make_leaf(rows, counts, global, scratch);
        let id = nodes.len();
        nodes.push(leaf);
        return id;
    }

    let mut left_cols = Vec::with_capacity(p);
    let mut right_cols = Vec::with_capacity(p);
    for col in node_cols {
        let mut lc = Vec::with_capacity(n_left_unique);
        let mut rc = Vec::with_capacity(n_right_unique);
        for r_u32 in col {
            if scratch.go_left[r_u32 as usize] != 0 {
                lc.push(r_u32);
            } else {
                rc.push(r_u32);
            }
        }
        left_cols.push(lc);
        right_cols.push(rc);
    }

    // Reserve placeholder for this internal node.
    let node_id = nodes.len();
    nodes.push(RsfNode::Split {
        feature: split.feature,
        threshold: split.threshold,
        left: 0,
        right: 0,
    });

    let left_id = build_node(
        left_cols,
        depth + 1,
        x,
        counts,
        global,
        cfg,
        mtry,
        rng,
        scratch,
        nodes,
    );
    let right_id = build_node(
        right_cols,
        depth + 1,
        x,
        counts,
        global,
        cfg,
        mtry,
        rng,
        scratch,
        nodes,
    );

    nodes[node_id] = RsfNode::Split {
        feature: split.feature,
        threshold: split.threshold,
        left: left_id,
        right: right_id,
    };
    node_id
}

fn build_single_tree(
    x: MatRef<'_, f64>,
    global: &GlobalSurvData,
    cfg: &RsfConfig,
    mtry: usize,
    mut rng: SoRng,
) -> SoResult<RsfTree> {
    let n = x.nrows();
    let p = x.ncols();
    let m = global.event_times.len();

    let mut counts = vec![0_u32; n];
    match cfg.sample_mode {
        RsfSampleMode::Bootstrap => {
            let picks = rng.sample_indices_with_replacement(n, n)?;
            for idx in picks {
                counts[idx] += 1;
            }
        }
        RsfSampleMode::Subsample { fraction } => {
            let k = ((fraction * (n as f64)).floor() as usize).clamp(2.min(n), n);
            let picks = rng.sample_indices_without_replacement(n, k)?;
            for idx in picks {
                counts[idx] = 1;
            }
        }
    }

    let mut oob_indices = Vec::new();
    let mut inbag_unique = 0usize;
    for (i, &c) in counts.iter().enumerate() {
        if c == 0 {
            oob_indices.push(i as u32);
        } else {
            inbag_unique += 1;
        }
    }

    // Filter global pre-sorted column lists once at the root in O(p * n).
    let mut root_cols = Vec::with_capacity(p);
    for sorted_col in &global.sorted_cols {
        let mut col = Vec::with_capacity(inbag_unique);
        for &r_u32 in sorted_col {
            if counts[r_u32 as usize] > 0 {
                col.push(r_u32);
            }
        }
        root_cols.push(col);
    }

    let mut scratch = TreeScratch::new(n, p, m);
    let mut nodes = Vec::with_capacity(64);
    let _root = build_node(
        root_cols,
        0,
        x,
        &counts,
        global,
        cfg,
        mtry,
        &mut rng,
        &mut scratch,
        &mut nodes,
    );

    Ok(RsfTree { nodes, oob_indices })
}

impl RandomSurvivalForest {
    /// Return a fluent [`RsfConfigBuilder`] for configuring a Random Survival Forest.
    #[must_use]
    pub fn builder() -> RsfConfigBuilder {
        RsfConfigBuilder::default()
    }

    /// Fit a Random Survival Forest ensemble on `(x, durations, events)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid/non-finite inputs, mismatched dimensions, zero observed
    /// events, or invalid configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &RsfConfig,
    ) -> SoResult<Self> {
        validate_design_survival(x, durations, events, false, false)?;
        let n = x.nrows();
        let p = x.ncols();
        config.validate(p)?;

        let mtry = config
            .mtry
            .unwrap_or_else(|| ((p as f64).sqrt().ceil() as usize).clamp(1, p));
        let global = prepare_global_data(x, durations, events)?;
        let streams = SoRng::seed(config.seed).split_streams(config.n_trees);

        let trees: Vec<RsfTree> = streams
            .into_par_iter()
            .map(|rng_b| build_single_tree(x, &global, config, mtry, rng_b))
            .collect::<SoResult<Vec<_>>>()?;

        // Compute OOB ensemble mortality and OOB Harrell C-index.
        let mut oob_sum = vec![0.0_f64; n];
        let mut oob_cnt = vec![0_usize; n];
        for tree in &trees {
            for &r_u32 in &tree.oob_indices {
                let i = r_u32 as usize;
                let leaf = tree.route_row(x, i);
                oob_sum[i] += tree.leaf_mortality(leaf);
                oob_cnt[i] += 1;
            }
        }

        let mut oob_mortality = vec![f64::NAN; n];
        let mut oob_t = Vec::new();
        let mut oob_e = Vec::new();
        let mut oob_neg_m = Vec::new();
        for i in 0..n {
            if oob_cnt[i] > 0 {
                let mort = oob_sum[i] / (oob_cnt[i] as f64);
                oob_mortality[i] = mort;
                oob_t.push(durations[i]);
                oob_e.push(events[i]);
                // Negate mortality: `concordance_index` expects higher = longer survival.
                oob_neg_m.push(-mort);
            }
        }

        let oob_c_index = if oob_t.len() >= 2 {
            concordance_index(&oob_t, &oob_e, &oob_neg_m).ok()
        } else {
            None
        };
        let oob_error = oob_c_index.map(|c| 1.0 - c);

        let mut model = Self {
            n_trees: trees.len(),
            trees,
            event_times: global.event_times,
            n_obs: n,
            n_features: p,
            config: config.clone(),
            oob_mortality,
            oob_c_index,
            oob_error,
            vimp: None,
        };

        if config.compute_vimp {
            model.vimp = Some(model.permutation_vimp(x, durations, events)?);
        }

        Ok(model)
    }

    /// Compute Ishwaran–Kogalur permutation variable importance (VIMP) for every feature
    /// using cached OOB indices and scalar leaf mortalities ($O(1)$ per leaf).
    ///
    /// Positive VIMP indicates that permuting feature $j$ degrades OOB concordance
    /// ($\text{VIMP}_j = \text{err}_{\text{OOB}}^{(j)} - \text{err}_{\text{OOB}}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `x`, `durations`, or `events` do not match the training dimensions
    /// or if OOB concordance error is unavailable.
    pub fn permutation_vimp(
        &self,
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
    ) -> SoResult<Vec<f64>> {
        validate_design_survival(x, durations, events, false, false)?;
        if x.nrows() != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "RandomSurvivalForest::permutation_vimp rows".to_owned(),
                expected: self.n_obs,
                actual: x.nrows(),
            });
        }
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "RandomSurvivalForest::permutation_vimp cols".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        let Some(base_err) = self.oob_error else {
            return Err(SoError::InsufficientObservations {
                context: "RandomSurvivalForest::permutation_vimp (OOB baseline)".to_owned(),
                required: 1,
                actual: 0,
            });
        };

        let mut oob_cnt = vec![0_usize; self.n_obs];
        for tree in &self.trees {
            for &r_u32 in &tree.oob_indices {
                oob_cnt[r_u32 as usize] += 1;
            }
        }
        let oob_rows: Vec<usize> = (0..self.n_obs).filter(|&i| oob_cnt[i] > 0).collect();
        let oob_t: Vec<f64> = oob_rows.iter().map(|&i| durations[i]).collect();
        let oob_e: Vec<bool> = oob_rows.iter().map(|&i| events[i]).collect();

        let vimp_base = SoRng::seed(self.config.seed ^ 0x5649_4D50);
        let vimp: Vec<f64> = (0..self.n_features)
            .into_par_iter()
            .map(|feat| -> SoResult<f64> {
                let mut rng = vimp_base.split_stream(feat as u64);
                let mut perm_sum = vec![0.0_f64; self.n_obs];
                for tree in &self.trees {
                    if tree.oob_indices.is_empty() {
                        continue;
                    }
                    let mut perm_src = tree.oob_indices.clone();
                    rng.shuffle(&mut perm_src);
                    for (&row_u32, &src_u32) in tree.oob_indices.iter().zip(perm_src.iter()) {
                        let i = row_u32 as usize;
                        let val = x[(src_u32 as usize, feat)];
                        let leaf = tree.route_row_permuted(x, i, feat, val);
                        perm_sum[i] += tree.leaf_mortality(leaf);
                    }
                }
                let neg_perm_mort: Vec<f64> = oob_rows
                    .iter()
                    .map(|&i| -(perm_sum[i] / (oob_cnt[i] as f64)))
                    .collect();
                let c_perm = concordance_index(&oob_t, &oob_e, &neg_perm_mort)?;
                Ok((1.0 - c_perm) - base_err)
            })
            .collect::<SoResult<Vec<_>>>()?;

        Ok(vimp)
    }

    fn validate_predict_x(&self, x: MatRef<'_, f64>, ctx: &str) -> SoResult<()> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: format!("{ctx} features"),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat(ctx, x)
    }

    /// Predict ensemble cumulative hazard function $\bar{H}(t \mid x_i)$ for each row of `x`
    /// evaluated at `times` (shape `(x.nrows(), times.len())`).
    ///
    /// If `times` is `None`, evaluates on the model's training [`Self::event_times`] grid.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on feature count mismatch or non-finite inputs.
    pub fn predict_chf(&self, x: MatRef<'_, f64>, times: Option<&[f64]>) -> SoResult<Mat<f64>> {
        self.validate_predict_x(x, "RandomSurvivalForest::predict_chf")?;
        let n_new = x.nrows();
        let inv_b = 1.0 / (self.n_trees as f64);

        match times {
            None => {
                let m = self.event_times.len();
                let mut out = Mat::<f64>::zeros(n_new, m);
                for i in 0..n_new {
                    for tree in &self.trees {
                        let leaf = tree.route_row(x, i);
                        let chf = tree.leaf_chf(leaf);
                        for (k, &h) in chf.iter().enumerate() {
                            out[(i, k)] += h;
                        }
                    }
                    for k in 0..m {
                        out[(i, k)] *= inv_b;
                    }
                }
                Ok(out)
            }
            Some(q_times) => {
                validate_non_empty("times", q_times)?;
                so_core::validate_finite_slice("times", q_times)?;
                let m_q = q_times.len();
                let grid_idx: Vec<Option<usize>> = q_times
                    .iter()
                    .map(|&t| {
                        let pos = self
                            .event_times
                            .partition_point(|&tau| tau.total_cmp(&t).is_le());
                        pos.checked_sub(1)
                    })
                    .collect();
                let mut out = Mat::<f64>::zeros(n_new, m_q);
                for i in 0..n_new {
                    for tree in &self.trees {
                        let leaf = tree.route_row(x, i);
                        let chf = tree.leaf_chf(leaf);
                        for (q, &opt_k) in grid_idx.iter().enumerate() {
                            if let Some(k) = opt_k {
                                out[(i, q)] += chf[k];
                            }
                        }
                    }
                    for q in 0..m_q {
                        out[(i, q)] *= inv_b;
                    }
                }
                Ok(out)
            }
        }
    }

    /// Predict ensemble Kaplan–Meier survival probabilities $\bar{S}(t \mid x_i)$ for each row
    /// of `x` evaluated at `times` (shape `(x.nrows(), times.len())`).
    ///
    /// If `times` is `None`, evaluates on the model's training [`Self::event_times`] grid.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on feature count mismatch or non-finite inputs.
    pub fn predict_survival(
        &self,
        x: MatRef<'_, f64>,
        times: Option<&[f64]>,
    ) -> SoResult<Mat<f64>> {
        self.validate_predict_x(x, "RandomSurvivalForest::predict_survival")?;
        let n_new = x.nrows();
        let inv_b = 1.0 / (self.n_trees as f64);

        match times {
            None => {
                let m = self.event_times.len();
                let mut out = Mat::<f64>::zeros(n_new, m);
                for i in 0..n_new {
                    for tree in &self.trees {
                        let leaf = tree.route_row(x, i);
                        let surv = tree.leaf_surv(leaf);
                        for (k, &s) in surv.iter().enumerate() {
                            out[(i, k)] += s;
                        }
                    }
                    for k in 0..m {
                        out[(i, k)] = (out[(i, k)] * inv_b).clamp(0.0, 1.0);
                    }
                }
                Ok(out)
            }
            Some(q_times) => {
                validate_non_empty("times", q_times)?;
                so_core::validate_finite_slice("times", q_times)?;
                let m_q = q_times.len();
                let grid_idx: Vec<Option<usize>> = q_times
                    .iter()
                    .map(|&t| {
                        let pos = self
                            .event_times
                            .partition_point(|&tau| tau.total_cmp(&t).is_le());
                        pos.checked_sub(1)
                    })
                    .collect();
                let mut out = Mat::<f64>::zeros(n_new, m_q);
                for i in 0..n_new {
                    for tree in &self.trees {
                        let leaf = tree.route_row(x, i);
                        let surv = tree.leaf_surv(leaf);
                        for (q, &opt_k) in grid_idx.iter().enumerate() {
                            out[(i, q)] += match opt_k {
                                Some(k) => surv[k],
                                None => 1.0,
                            };
                        }
                    }
                    for q in 0..m_q {
                        out[(i, q)] = (out[(i, q)] * inv_b).clamp(0.0, 1.0);
                    }
                }
                Ok(out)
            }
        }
    }

    /// Predict scalar ensemble mortality (risk score) $M(x_i) = \sum_{m=1}^M \bar{H}(\tau_m \mid x_i)$
    /// in $O(n_{\text{new}} B \cdot \text{depth})$ using cached scalar leaf mortalities.
    ///
    /// Higher values indicate higher predicted risk (shorter survival).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on feature count mismatch or non-finite inputs.
    pub fn predict_risk(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        self.validate_predict_x(x, "RandomSurvivalForest::predict_risk")?;
        let n_new = x.nrows();
        let inv_b = 1.0 / (self.n_trees as f64);
        let mut risks = vec![0.0_f64; n_new];
        for (i, slot) in risks.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for tree in &self.trees {
                let leaf = tree.route_row(x, i);
                sum += tree.leaf_mortality(leaf);
            }
            *slot = sum * inv_b;
        }
        Ok(risks)
    }
}

impl Predictable<MatRef<'_, f64>> for RandomSurvivalForest {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        self.predict_risk(*input)
    }
}

impl Predictable<Mat<f64>> for RandomSurvivalForest {
    type Output = Vec<f64>;

    fn predict(&self, input: &Mat<f64>) -> SoResult<Self::Output> {
        self.predict_risk(input.as_ref())
    }
}
