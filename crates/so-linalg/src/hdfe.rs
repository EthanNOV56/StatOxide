//! High-Dimensional Fixed-Effects (HDFE) multi-way demeaning engine.
//!
//! Implements Correia (2015) iterative singleton pruning, Union–Find connected-component
//! absorbed degrees-of-freedom calculation, exact single-pass $O(n)$ 1-way demeaning,
//! and Conjugate-Gradient-accelerated symmetric alternating projections (Halperin /
//! Gaure `lfe` / Berge `fixest`) for $G \ge 2$ fixed-effect dimensions with optional
//! analytic observation weights.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use linearspan::core::execute_chunks;
use so_core::{SoError, SoResult, WeightKind, Weights, validate_finite_slice, validate_positive};

use crate::Par;

const DEFAULT_HDFE_TOL: f64 = 1e-10;
const DEFAULT_HDFE_MAX_ITER: usize = 10_000;
const PARALLEL_WORK_THRESHOLD: usize = 65_536;
const MAX_DIRECT_LUT_SPAN: usize = 2_097_152;

/// Disjoint-set union (Union–Find) with path halving and union by rank.
struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
            rank: vec![0; size],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        match self.rank[ra].cmp(&self.rank[rb]) {
            std::cmp::Ordering::Less => self.parent[ra] = rb,
            std::cmp::Ordering::Greater => self.parent[rb] = ra,
            std::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] = self.rank[ra].saturating_add(1);
            }
        }
    }
}

fn count_bipartite_components(
    g_left: &[u32],
    k_left: usize,
    g_right: &[u32],
    k_right: usize,
) -> usize {
    let total = k_left + k_right;
    let mut dsu = DisjointSet::new(total);
    for (&u, &v) in g_left.iter().zip(g_right.iter()) {
        dsu.union(u as usize, k_left + (v as usize));
    }
    let mut components = 0usize;
    for node in 0..total {
        if dsu.find(node) == node {
            components += 1;
        }
    }
    components
}

/// Compute `(connected_components, redundant_fe, absorbed_dof)` over a slice of FE dimensions.
///
/// - `dims.is_empty()`: `(1, 0, 0)`
/// - `dims.len() == 1`: `(1, 0, K_{d0})` (exact)
/// - `dims.len() == 2`: `K_{d0} + K_{d1} - C(d0, d1)` (exact bipartite theorem, ACK 2002)
/// - `dims.len() >= 3`: pairwise Union-Find upper deduction (Correia / Berge)
fn compute_absorbed_dof(
    compact_groups: &[Vec<u32>],
    group_counts: &[usize],
    dims: &[usize],
) -> (usize, usize, usize) {
    if dims.is_empty() {
        return (1, 0, 0);
    }
    let (connected_components, redundant_fe) = if dims.len() == 1 {
        (1usize, 0usize)
    } else {
        let d0 = dims[0];
        let d1 = dims[1];
        let c01 = count_bipartite_components(
            &compact_groups[d0],
            group_counts[d0],
            &compact_groups[d1],
            group_counts[d1],
        );
        let mut redundant = c01;
        for pos in 2..dims.len() {
            let g = dims[pos];
            let mut max_comp = 0usize;
            for &h in &dims[..pos] {
                let c_hg = count_bipartite_components(
                    &compact_groups[h],
                    group_counts[h],
                    &compact_groups[g],
                    group_counts[g],
                );
                max_comp = max_comp.max(c_hg);
            }
            redundant += max_comp;
        }
        (c01, redundant)
    };
    let total_levels: usize = dims.iter().map(|&d| group_counts[d]).sum();
    let absorbed_dof = total_levels.saturating_sub(redundant_fe);
    (connected_components, redundant_fe, absorbed_dof)
}

/// Specification for multi-way High-Dimensional Fixed-Effects (HDFE) absorption.
#[derive(Debug, Clone)]
pub struct HdfeSpec {
    /// Fixed-effect category labels per dimension (`fe_groups[g][i]` is the raw label
    /// of observation `i` in dimension `g`). Labels may be arbitrary `usize` values.
    pub fe_groups: Vec<Vec<usize>>,
    /// Optional non-negative observation weights of length `n`.
    pub weights: Option<Vec<f64>>,
    /// Weight semantics (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    pub weight_kind: WeightKind,
    /// Relative convergence tolerance on weighted group-mean residuals (default: `1e-10`).
    pub tol: f64,
    /// Maximum CG iterations per demeaned column (default: `10_000`).
    pub max_iter: usize,
    /// Whether to iteratively prune singleton observations (Correia 2015; default: `true`).
    pub drop_singletons: bool,
}

impl HdfeSpec {
    /// Create a new HDFE specification for $G \ge 1$ fixed-effect dimensions.
    ///
    /// Defaults: unweighted (`weights = None`), `tol = 1e-10`, `max_iter = 10_000`,
    /// `drop_singletons = true`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `fe_groups` is empty or has zero observations,
    /// or [`SoError::DimensionMismatch`] if fixed-effect slices have different lengths.
    pub fn new(fe_groups: &[&[usize]]) -> SoResult<Self> {
        if fe_groups.is_empty() {
            return Err(SoError::InvalidInput(
                "HdfeSpec::new requires at least one fixed-effect dimension".to_owned(),
            ));
        }
        let n = fe_groups[0].len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HdfeSpec::new".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for (dim, slice) in fe_groups.iter().enumerate() {
            if slice.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeSpec fixed-effect dimension {dim}"),
                    expected: n,
                    actual: slice.len(),
                });
            }
        }
        Ok(Self {
            fe_groups: fe_groups.iter().map(|s| s.to_vec()).collect(),
            weights: None,
            weight_kind: WeightKind::Uniform,
            tol: DEFAULT_HDFE_TOL,
            max_iter: DEFAULT_HDFE_MAX_ITER,
            drop_singletons: true,
        })
    }

    /// Attach non-negative analytic observation weights of length `n`.
    ///
    /// Observations with weight `0.0` are excluded from the active sample.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `weights.len() != n`,
    /// [`SoError::NonFiniteInput`] if any weight is non-finite, or
    /// [`SoError::InvalidInput`] if any weight is negative or all weights are zero.
    pub fn with_weights(mut self, weights: &[f64]) -> SoResult<Self> {
        let n = self.fe_groups.first().map_or(0, Vec::len);
        if weights.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "HdfeSpec::with_weights".to_owned(),
                expected: n,
                actual: weights.len(),
            });
        }
        validate_finite_slice("weights", weights)?;
        let mut has_positive = false;
        for (i, &w) in weights.iter().enumerate() {
            if w < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "HDFE weight at index {i} must be non-negative, got {w}"
                )));
            }
            if w > 0.0 {
                has_positive = true;
            }
        }
        if !has_positive {
            return Err(SoError::InvalidInput(
                "HDFE weights must contain at least one strictly positive value".to_owned(),
            ));
        }
        self.weights = Some(weights.to_vec());
        self.weight_kind = WeightKind::Analytic;
        Ok(self)
    }

    /// Attach typed observation [`Weights`] (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    ///
    /// - Rows with weight `0.0` are excluded from active rows and FE singleton counts.
    /// - Under [`Weights::Frequency`], a fixed-effect level `g` is a singleton iff its frequency
    ///   sum `sum_{i in g} w_i == 1` (a single compressed row with `fw >= 2` is not a singleton).
    /// - Under `Uniform`, `Analytic`, and `Sampling`, a level `g` is a singleton iff its active
    ///   row count `|{i in g : w_i > 0}| == 1`.
    ///
    /// # Errors
    ///
    /// Propagates any validation error from [`Weights::validate_len`].
    pub fn with_typed_weights(mut self, weights: &Weights) -> SoResult<Self> {
        let n = self.fe_groups.first().map_or(0, Vec::len);
        weights.validate_len(n)?;
        self.weight_kind = weights.kind();
        self.weights = weights
            .as_slice()
            .map(|s| s.iter().map(|&v| if v == 0.0 { 0.0 } else { v }).collect());
        Ok(self)
    }

    /// Set convergence tolerance on the relative weighted group-mean norm.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `tol <= 0` or non-finite.
    pub fn with_tol(mut self, tol: f64) -> SoResult<Self> {
        validate_positive("tol", tol)?;
        self.tol = tol;
        Ok(self)
    }

    /// Set maximum CG iterations per column.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `max_iter == 0`.
    pub fn with_max_iter(mut self, max_iter: usize) -> SoResult<Self> {
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HdfeSpec::with_max_iter requires max_iter >= 1".to_owned(),
            ));
        }
        self.max_iter = max_iter;
        Ok(self)
    }

    /// Enable or disable iterative singleton pruning (Correia 2015).
    #[must_use]
    pub fn with_drop_singletons(mut self, drop_singletons: bool) -> Self {
        self.drop_singletons = drop_singletons;
        self
    }

    /// Validate specification, iteratively prune singletons (if enabled), compact active
    /// group indices, and compute connected components and absorbed degrees of freedom.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::InsufficientObservations`] if no
    /// active observations remain after pruning.
    pub fn prepare(&self) -> SoResult<HdfeResult> {
        if self.fe_groups.is_empty() {
            return Err(SoError::InvalidInput(
                "HdfeSpec requires at least one fixed-effect dimension".to_owned(),
            ));
        }
        validate_positive("tol", self.tol)?;
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "HdfeSpec max_iter must be at least 1".to_owned(),
            ));
        }

        let n_obs = self.fe_groups[0].len();
        if n_obs == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HdfeSpec::prepare".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for (dim, grp) in self.fe_groups.iter().enumerate() {
            if grp.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeSpec fixed-effect dimension {dim}"),
                    expected: n_obs,
                    actual: grp.len(),
                });
            }
        }

        let mut active_mask = vec![true; n_obs];
        if self.weight_kind == WeightKind::Frequency {
            let Some(ref w) = self.weights else {
                return Err(SoError::InvalidInput(
                    "HdfeSpec with WeightKind::Frequency requires frequency weights".to_owned(),
                ));
            };
            Weights::Frequency(w.clone()).validate_len(n_obs)?;
            for (&wi, mask) in w.iter().zip(active_mask.iter_mut()) {
                if wi == 0.0 {
                    *mask = false;
                }
            }
        } else if let Some(ref w) = self.weights {
            if w.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: "HdfeSpec weights".to_owned(),
                    expected: n_obs,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            for (i, (&wi, mask)) in w.iter().zip(active_mask.iter_mut()).enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "HDFE weight at index {i} must be non-negative, got {wi}"
                    )));
                }
                if wi == 0.0 {
                    *mask = false;
                }
            }
        }

        let n_fe_dims = self.fe_groups.len();

        // Compact raw group labels to dense 0..k_init indices for fast singleton pruning.
        // Use a direct O(1) lookup table when raw labels occupy a compact integer span and
        // fall back to HashMap otherwise; both paths assign identical first-appearance IDs.
        let mut dense_full: Vec<Vec<usize>> = Vec::with_capacity(n_fe_dims);
        let mut init_counts: Vec<usize> = Vec::with_capacity(n_fe_dims);
        let lut_cap = n_obs.saturating_mul(2).clamp(65_536, MAX_DIRECT_LUT_SPAN);
        let fits_u32_id = u32::try_from(n_obs).is_ok_and(|n| n < u32::MAX);
        for grp in &self.fe_groups {
            let mut min_raw = usize::MAX;
            let mut max_raw = 0usize;
            for &raw in grp {
                min_raw = min_raw.min(raw);
                max_raw = max_raw.max(raw);
            }
            let span = max_raw - min_raw;
            let mut ids = Vec::with_capacity(n_obs);
            if fits_u32_id && span < lut_cap {
                let mut lut = vec![u32::MAX; span + 1];
                let mut next_id = 0u32;
                for &raw in grp {
                    let slot = &mut lut[raw - min_raw];
                    let id = if *slot == u32::MAX {
                        let assigned = next_id;
                        *slot = assigned;
                        next_id += 1;
                        assigned
                    } else {
                        *slot
                    };
                    ids.push(id as usize);
                }
                init_counts.push(next_id as usize);
            } else {
                let mut map: HashMap<usize, usize> = HashMap::new();
                for &raw in grp {
                    let next_id = map.len();
                    let id = *map.entry(raw).or_insert(next_id);
                    ids.push(id);
                }
                init_counts.push(map.len());
            }
            dense_full.push(ids);
        }

        let initial_active = active_mask.iter().filter(|&&a| a).count();
        if initial_active == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HDFE active sample".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Iterative singleton pruning (Correia 2015) until fixed point.
        // Under Frequency weights, an FE level is a singleton iff sum_{i in g} w_i <= 1;
        // under Uniform / Analytic / Sampling, iff active row count |{i in g : w_i > 0}| <= 1.
        let mut n_singletons_dropped = 0usize;
        if self.drop_singletons {
            let freq_weights = if self.weight_kind == WeightKind::Frequency {
                self.weights.as_deref()
            } else {
                None
            };
            let mut counts: Vec<Vec<u64>> = init_counts.iter().map(|&k| vec![0u64; k]).collect();
            loop {
                for c in &mut counts {
                    c.fill(0);
                }
                for (g, ids) in dense_full.iter().enumerate() {
                    let c_g = &mut counts[g];
                    if let Some(fw) = freq_weights {
                        for ((&id, &is_active), &wi) in
                            ids.iter().zip(active_mask.iter()).zip(fw.iter())
                        {
                            if is_active {
                                c_g[id] = c_g[id].saturating_add(wi as u64);
                            }
                        }
                    } else {
                        for (&id, &is_active) in ids.iter().zip(active_mask.iter()) {
                            if is_active {
                                c_g[id] += 1;
                            }
                        }
                    }
                }

                let mut dropped_this_pass = 0usize;
                for (i, is_active) in active_mask.iter_mut().enumerate() {
                    if !*is_active {
                        continue;
                    }
                    let is_singleton = dense_full
                        .iter()
                        .zip(counts.iter())
                        .any(|(ids, c_g)| c_g[ids[i]] <= 1);
                    if is_singleton {
                        *is_active = false;
                        dropped_this_pass += 1;
                    }
                }
                n_singletons_dropped += dropped_this_pass;
                if dropped_this_pass == 0 {
                    break;
                }
            }
        }

        let active_indices: Vec<usize> = active_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| a.then_some(i))
            .collect();
        let n_active = active_indices.len();
        if n_active == 0 {
            return Err(SoError::InsufficientObservations {
                context: "HDFE active sample after singleton pruning".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if u32::try_from(n_active).is_err() {
            return Err(SoError::InvalidInput(format!(
                "HdfeSpec::prepare: active observation count {n_active} exceeds u32::MAX ({})",
                u32::MAX
            )));
        }

        let raw_active_weights = self.weights.as_ref().map(|w| {
            active_indices
                .iter()
                .map(|&idx| w[idx])
                .collect::<Vec<f64>>()
        });

        // Re-compact active observations into contiguous 0..K_g u32 group indices and validate
        // raw group weight sums and reciprocals (guarding subnormal underflow and overflow).
        let mut compact_groups: Vec<Vec<u32>> = Vec::with_capacity(n_fe_dims);
        let mut group_counts: Vec<usize> = Vec::with_capacity(n_fe_dims);
        let mut raw_group_inv_weights: Vec<Vec<f64>> = Vec::with_capacity(n_fe_dims);
        let mut raw_min_inv = f64::INFINITY;
        let mut raw_max_inv = 0.0_f64;

        for (g, raw_ids) in dense_full.iter().enumerate() {
            let mut remap = vec![u32::MAX; init_counts[g]];
            let mut next_id = 0usize;
            let mut compact = Vec::with_capacity(n_active);
            for &orig_i in &active_indices {
                let raw_id = raw_ids[orig_i];
                let mapped = if remap[raw_id] == u32::MAX {
                    let id_u32 = u32::try_from(next_id).map_err(|_| {
                        SoError::InvalidInput(format!(
                            "HdfeSpec::prepare: active group count {next_id} exceeds u32::MAX"
                        ))
                    })?;
                    if id_u32 == u32::MAX {
                        return Err(SoError::InvalidInput(format!(
                            "HdfeSpec::prepare: active group index exceeds maximum u32 index ({})",
                            u32::MAX - 1
                        )));
                    }
                    remap[raw_id] = id_u32;
                    next_id += 1;
                    id_u32
                } else {
                    remap[raw_id]
                };
                compact.push(mapped);
            }

            let mut weight_sums = vec![0.0_f64; next_id];
            if let Some(ref aw) = raw_active_weights {
                for (&grp_id, &wt) in compact.iter().zip(aw.iter()) {
                    weight_sums[grp_id as usize] += wt;
                }
            } else {
                for &grp_id in &compact {
                    weight_sums[grp_id as usize] += 1.0;
                }
            }
            let mut inv_w = Vec::with_capacity(next_id);
            for s in weight_sums {
                if !s.is_finite() {
                    return Err(SoError::NumericalInstability(
                        "HDFE group weight sum overflowed finite precision".to_owned(),
                    ));
                }
                let inv = 1.0 / s;
                if !inv.is_finite() || inv <= 0.0 {
                    return Err(SoError::NumericalInstability(
                        "HDFE group weight sum underflowed reciprocal precision".to_owned(),
                    ));
                }
                raw_min_inv = raw_min_inv.min(inv);
                raw_max_inv = raw_max_inv.max(inv);
                inv_w.push(inv);
            }

            group_counts.push(next_id);
            compact_groups.push(compact);
            raw_group_inv_weights.push(inv_w);
        }

        let raw_inv_weight_bounds = if raw_min_inv.is_finite() && raw_max_inv > 0.0 {
            Some((raw_min_inv, raw_max_inv))
        } else {
            None
        };

        // Power-of-two internal weight normalization when w_max lies outside [2^-20, 2^20].
        // Exact exponent shift preserves mantissas with 0-ULP distortion and keeps CG inner
        // products and group-mean norms strictly invariant under proportional weight scaling.
        let (active_weights, group_inv_weights, weight_scale, weight_scale_sqrt) = if let Some(aw) =
            raw_active_weights
        {
            let w_max = crate::inf_norm(&aw);
            let lo = 2.0_f64.powi(-20);
            let hi = 2.0_f64.powi(20);
            if !(lo..=hi).contains(&w_max) && w_max > 0.0 {
                let s_w = crate::exact_pow2_scale(w_max);
                let norm_attempt: Option<(Vec<f64>, Vec<Vec<f64>>)> =
                    if s_w.is_finite() && s_w > 0.0 {
                        let mut norm_aw = Vec::with_capacity(aw.len());
                        let mut ok = true;
                        for &wi in &aw {
                            let wn = wi / s_w;
                            if !wn.is_finite() || wn <= 0.0 {
                                ok = false;
                                break;
                            }
                            norm_aw.push(wn);
                        }
                        if ok {
                            let mut norm_inv_all = Vec::with_capacity(n_fe_dims);
                            for (compact, &k_g) in compact_groups.iter().zip(group_counts.iter()) {
                                let mut nsums = vec![0.0_f64; k_g];
                                for (&grp_id, &wn) in compact.iter().zip(norm_aw.iter()) {
                                    nsums[grp_id as usize] += wn;
                                }
                                let mut ninv = Vec::with_capacity(k_g);
                                for ns in nsums {
                                    let iv = 1.0 / ns;
                                    if !ns.is_finite() || !iv.is_finite() || iv <= 0.0 {
                                        ok = false;
                                        break;
                                    }
                                    ninv.push(iv);
                                }
                                if !ok {
                                    break;
                                }
                                norm_inv_all.push(ninv);
                            }
                            if ok {
                                Some((norm_aw, norm_inv_all))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                if let Some((norm_aw, norm_inv_all)) = norm_attempt {
                    (Some(norm_aw), norm_inv_all, s_w, s_w.sqrt())
                } else {
                    (Some(aw), raw_group_inv_weights, 1.0, 1.0)
                }
            } else {
                (Some(aw), raw_group_inv_weights, 1.0, 1.0)
            }
        } else {
            (None, raw_group_inv_weights, 1.0, 1.0)
        };

        let all_dims: Vec<usize> = (0..n_fe_dims).collect();
        let (connected_components, redundant_fe, absorbed_dof) =
            compute_absorbed_dof(&compact_groups, &group_counts, &all_dims);

        Ok(HdfeResult {
            n_obs,
            n_active,
            n_singletons_dropped,
            active_mask,
            n_fe_dims,
            group_counts,
            connected_components,
            redundant_fe,
            absorbed_dof,
            active_indices,
            compact_groups,
            group_inv_weights,
            active_weights,
            raw_inv_weight_bounds,
            weight_scale,
            weight_scale_sqrt,
            weight_kind: self.weight_kind,
            tol: self.tol,
            max_iter: self.max_iter,
        })
    }

    /// Convenience wrapper that prepares the HDFE structure and demeans all columns.
    ///
    /// # Errors
    ///
    /// Returns any error from [`HdfeSpec::prepare`] or [`HdfeResult::demean_columns`].
    pub fn demean_columns(&self, cols: &[&[f64]]) -> SoResult<HdfeDemeanOutput> {
        let prepared = self.prepare()?;
        prepared.demean_columns(cols)
    }
}

/// Prepared HDFE structure containing singleton pruning masks, connected-component
/// diagnostics, exact absorbed degrees of freedom, and precomputed group weight tables.
#[derive(Debug, Clone)]
pub struct HdfeResult {
    /// Original number of input observations.
    pub n_obs: usize,
    /// Number of active observations retained after zero-weight and singleton pruning.
    pub n_active: usize,
    /// Number of singleton observations iteratively pruned.
    pub n_singletons_dropped: usize,
    /// Boolean mask of length `n_obs` (`true` for retained active observations).
    pub active_mask: Vec<bool>,
    /// Number of absorbed fixed-effect dimensions $G$.
    pub n_fe_dims: usize,
    /// Number of active distinct levels $K_g$ in each fixed-effect dimension.
    pub group_counts: Vec<usize>,
    /// Connected components of the primary bipartite graph `(FE 0, FE 1)` (`1` for 1-way FE).
    pub connected_components: usize,
    /// Number of redundant fixed-effect constraints deducted from $\sum_g K_g$.
    pub redundant_fe: usize,
    /// Absorbed fixed-effect degrees of freedom ($\sum_g K_g - \text{redundant\_fe}$).
    pub absorbed_dof: usize,

    active_indices: Vec<usize>,
    compact_groups: Vec<Vec<u32>>,
    group_inv_weights: Vec<Vec<f64>>,
    active_weights: Option<Vec<f64>>,
    raw_inv_weight_bounds: Option<(f64, f64)>,
    weight_scale: f64,
    weight_scale_sqrt: f64,
    weight_kind: WeightKind,
    tol: f64,
    max_iter: usize,
}

/// Output of [`HdfeSpec::demean_columns`] / [`HdfeResult::demean_columns`].
#[derive(Debug, Clone)]
pub struct HdfeDemeanOutput {
    /// Structural HDFE metadata (active mask, singletons dropped, connected components, DOF).
    pub info: HdfeResult,
    /// Demeaned columns over the active sample: `demeaned[c]` has length `info.n_active`.
    pub demeaned: Vec<Vec<f64>>,
    /// Number of iterations executed per column.
    pub iterations: Vec<usize>,
    /// Maximum weighted group-mean orthogonality residual across all demeaned columns.
    pub max_residual: f64,
}

impl HdfeDemeanOutput {
    /// Expand demeaned column `col_idx` back to original length `info.n_obs`, inserting
    /// `0.0` at dropped singleton / zero-weight rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `col_idx >= self.demeaned.len()`.
    pub fn expand_column(&self, col_idx: usize) -> SoResult<Vec<f64>> {
        let Some(col) = self.demeaned.get(col_idx) else {
            return Err(SoError::InvalidInput(format!(
                "HdfeDemeanOutput::expand_column: column index {col_idx} out of range (len={})",
                self.demeaned.len()
            )));
        };
        let mut out = vec![0.0_f64; self.info.n_obs];
        for (&orig_idx, &val) in self.info.active_indices.iter().zip(col.iter()) {
            out[orig_idx] = val;
        }
        Ok(out)
    }
}

type DemeanedColumn = (Vec<f64>, usize, f64);

struct CgScratch {
    group_sums: Vec<f64>,
    r: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
}

impl CgScratch {
    fn new(cg_vec_len: usize, max_groups: usize) -> Self {
        Self {
            group_sums: vec![0.0_f64; max_groups],
            r: vec![0.0_f64; cg_vec_len],
            p: vec![0.0_f64; cg_vec_len],
            q: vec![0.0_f64; cg_vec_len],
        }
    }
}

impl HdfeResult {
    /// Original row indices retained in the active sample (length `self.n_active`).
    #[must_use]
    pub fn active_indices(&self) -> &[usize] {
        &self.active_indices
    }

    /// Convergence tolerance used by this prepared HDFE projector.
    #[must_use]
    pub fn tol(&self) -> f64 {
        self.tol
    }

    /// Compact `0..group_counts[dim]` active-sample group IDs for fixed-effect dimension `dim`.
    #[must_use]
    pub fn compact_group_ids(&self, dim: usize) -> Option<&[u32]> {
        self.compact_groups.get(dim).map(Vec::as_slice)
    }

    /// Minimum and maximum raw (caller-scale) reciprocal active group weight sums
    /// `(min_inv_w, max_inv_w)` across all fixed-effect dimensions.
    #[must_use]
    pub fn group_inv_weight_bounds(&self) -> Option<(f64, f64)> {
        self.raw_inv_weight_bounds
    }

    /// Power-of-two internal weight scale factor applied during HDFE preparation (`1.0` for
    /// unweighted or ordinary-magnitude weights).
    #[must_use]
    pub fn weight_scale(&self) -> f64 {
        self.weight_scale
    }

    /// Observation weight semantics configured for this prepared HDFE projector.
    #[must_use]
    pub fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    /// Compute absorbed fixed-effect degrees of freedom for a subset of prepared FE dimensions
    /// over the exact active sample without re-hashing raw group labels.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any dimension index is out of bounds or duplicated.
    pub fn absorbed_dof_for_dims(&self, dims: &[usize]) -> SoResult<usize> {
        let mut seen = vec![false; self.n_fe_dims];
        for &d in dims {
            if d >= self.n_fe_dims {
                return Err(SoError::InvalidInput(format!(
                    "HdfeResult::absorbed_dof_for_dims: dimension {d} out of bounds (n_fe_dims={})",
                    self.n_fe_dims
                )));
            }
            if seen[d] {
                return Err(SoError::InvalidInput(format!(
                    "HdfeResult::absorbed_dof_for_dims: duplicate dimension {d}"
                )));
            }
            seen[d] = true;
        }
        let (_, _, dof) = compute_absorbed_dof(&self.compact_groups, &self.group_counts, dims);
        Ok(dof)
    }

    fn weighted_dot(&self, a: &[f64], b: &[f64]) -> SoResult<f64> {
        let res = if let Some(ref w) = self.active_weights {
            crate::view::weighted_dot(a, b, w)
        } else {
            crate::view::dot(a, b)
        };
        match res {
            Ok(v) => Ok(v),
            Err(SoError::NumericalInstability(_))
                if crate::inf_norm(a) <= 1e100
                    && crate::inf_norm(b) <= 1e100
                    && self
                        .active_weights
                        .as_deref()
                        .is_none_or(|w| crate::inf_norm(w) <= 1e20) =>
            {
                Ok(0.0)
            }
            Err(e) => Err(e),
        }
    }

    fn weighted_norm_sq(&self, v: &[f64]) -> SoResult<f64> {
        let nrm = if let Some(ref w) = self.active_weights {
            crate::view::weighted_l2_norm(v, w)?
        } else {
            crate::view::l2_norm(v)
        };
        let sq = nrm * nrm;
        if !sq.is_finite() {
            return Err(SoError::NumericalInstability(
                "HDFE weighted squared norm overflowed finite precision".to_owned(),
            ));
        }
        Ok(sq)
    }

    fn demean_dim_in_place(&self, dim: usize, v: &mut [f64], group_sums: &mut [f64]) {
        let k_g = self.group_counts[dim];
        let sums = &mut group_sums[..k_g];
        sums.fill(0.0);
        let groups = &self.compact_groups[dim];
        let inv_w = &self.group_inv_weights[dim];

        if let Some(ref w) = self.active_weights {
            for ((&grp_id, &val), &wt) in groups.iter().zip(v.iter()).zip(w.iter()) {
                sums[grp_id as usize] += wt * val;
            }
        } else {
            for (&grp_id, &val) in groups.iter().zip(v.iter()) {
                sums[grp_id as usize] += val;
            }
        }

        for (s, &iw) in sums.iter_mut().zip(inv_w.iter()) {
            *s *= iw;
        }

        for (&grp_id, val) in groups.iter().zip(v.iter_mut()) {
            *val -= sums[grp_id as usize];
        }
    }

    /// Apply the $W$-self-adjoint symmetric alternating demeaning operator
    /// $T = M_0 M_1 \cdots M_{G-1} \cdots M_1 M_0$ in place.
    fn apply_sym_demeaning(&self, v: &mut [f64], group_sums: &mut [f64]) {
        for g in 0..self.n_fe_dims {
            self.demean_dim_in_place(g, v, group_sums);
        }
        for g in (0..(self.n_fe_dims - 1)).rev() {
            self.demean_dim_in_place(g, v, group_sums);
        }
    }

    /// Compute $\max_{g \in 0..G} \|P_g e\|_W$, the exact weighted group-mean orthogonality error.
    fn max_group_mean_norm(&self, e: &[f64], group_sums: &mut [f64]) -> f64 {
        let mut max_err_sq = 0.0_f64;
        for dim in 0..self.n_fe_dims {
            let k_g = self.group_counts[dim];
            let sums = &mut group_sums[..k_g];
            sums.fill(0.0);
            let groups = &self.compact_groups[dim];
            let inv_w = &self.group_inv_weights[dim];

            if let Some(ref w) = self.active_weights {
                for ((&grp_id, &val), &wt) in groups.iter().zip(e.iter()).zip(w.iter()) {
                    sums[grp_id as usize] += wt * val;
                }
            } else {
                for (&grp_id, &val) in groups.iter().zip(e.iter()) {
                    sums[grp_id as usize] += val;
                }
            }

            let mut norm_sq = 0.0_f64;
            for (&s, &iw) in sums.iter().zip(inv_w.iter()) {
                let mean = s * iw;
                norm_sq += mean * s;
            }
            max_err_sq = max_err_sq.max(norm_sq);
        }
        max_err_sq.sqrt()
    }

    fn compute_operator_residual(&self, e: &[f64], scratch: &mut CgScratch) -> SoResult<f64> {
        scratch.r.copy_from_slice(e);
        self.apply_sym_demeaning(&mut scratch.r, &mut scratch.group_sums);
        for (ri, &ei) in scratch.r.iter_mut().zip(e.iter()) {
            *ri = ei - *ri;
        }
        self.weighted_norm_sq(&scratch.r)
    }

    fn demean_single_active(
        &self,
        y_active: &[f64],
        scratch: &mut CgScratch,
    ) -> SoResult<(Vec<f64>, usize, f64)> {
        let max_abs = crate::inf_norm(y_active);
        if max_abs == 0.0 {
            return Ok((vec![0.0_f64; self.n_active], 0, 0.0));
        }

        // Rescale when either `max_abs` or unscaled weighted squared norm risks IEEE-754
        // underflow/overflow (including heterogeneous extreme weights on moderate-scale y).
        let raw_norm_sq = if (1e-100..=1e100).contains(&max_abs) {
            match self.weighted_norm_sq(y_active) {
                Ok(v) => Some(v),
                Err(SoError::NumericalInstability(_)) => None,
                Err(e) => return Err(e),
            }
        } else {
            None
        };

        let (e, iters, err) =
            if let Some(norm_sq) = raw_norm_sq.filter(|v| (1e-200..=1e200).contains(v)) {
                self.demean_single_active_core(y_active, norm_sq, scratch)?
            } else {
                let y_scaled: Vec<f64> = y_active.iter().map(|&v| v / max_abs).collect();
                let scaled_norm_sq = self.weighted_norm_sq(&y_scaled)?;
                let (mut e_s, iters, err_s) =
                    self.demean_single_active_core(&y_scaled, scaled_norm_sq, scratch)?;
                crate::view::scal(max_abs, &mut e_s);
                if e_s.iter().any(|v| !v.is_finite()) {
                    return Err(SoError::NumericalInstability(
                        "HDFE demeaned output overflowed finite precision".to_owned(),
                    ));
                }
                let err_unscaled = err_s * max_abs;
                let err_out = if err_unscaled.is_finite() {
                    err_unscaled
                } else {
                    err_s
                };
                (e_s, iters, err_out)
            };

        let err_weighted = err * self.weight_scale_sqrt;
        let final_err = if err_weighted.is_finite() {
            err_weighted
        } else {
            err
        };
        Ok((e, iters, final_err))
    }

    fn demean_single_active_core(
        &self,
        y_active: &[f64],
        y_norm_w_sq: f64,
        scratch: &mut CgScratch,
    ) -> SoResult<(Vec<f64>, usize, f64)> {
        if !y_norm_w_sq.is_finite() {
            return Err(SoError::NumericalInstability(
                "HDFE weighted input norm overflowed finite precision".to_owned(),
            ));
        }
        let y_norm_w = y_norm_w_sq.sqrt();
        if y_norm_w == 0.0 {
            return Err(SoError::NumericalInstability(
                "HDFE weighted input norm underflowed to zero".to_owned(),
            ));
        }

        // Exact single-pass O(n) 1-way FE demeaning.
        if self.n_fe_dims == 1 {
            let mut e = y_active.to_vec();
            self.demean_dim_in_place(0, &mut e, &mut scratch.group_sums);
            if e.iter().any(|v| !v.is_finite()) {
                return Err(SoError::NumericalInstability(
                    "HDFE 1-way demeaning produced non-finite output".to_owned(),
                ));
            }
            let err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
            return Ok((e, 1, err));
        }

        // Pure relative stopping target preserves exact scale equivariance M_F(a * v) = a * M_F(v).
        let target = (self.tol * y_norm_w).max(f64::MIN_POSITIVE);
        let mut e = y_active.to_vec();
        self.demean_dim_in_place(0, &mut e, &mut scratch.group_sums);

        let mut last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
        if last_err <= target {
            return Ok((e, 1, last_err));
        }

        let mut rho = self.compute_operator_residual(&e, scratch)?;
        scratch.p.copy_from_slice(&scratch.r);

        for iter in 1..=self.max_iter {
            scratch.q.copy_from_slice(&scratch.p);
            self.apply_sym_demeaning(&mut scratch.q, &mut scratch.group_sums);
            for (qi, &pi) in scratch.q.iter_mut().zip(scratch.p.iter()) {
                *qi = pi - *qi;
            }

            let p_q = self.weighted_dot(&scratch.p, &scratch.q)?;
            let p_norm_sq = self.weighted_norm_sq(&scratch.p)?;
            if !p_q.is_finite() || !p_norm_sq.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HDFE CG encountered non-finite inner product".to_owned(),
                ));
            }

            if p_q <= 1e-30 * p_norm_sq {
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                // One symmetric projection step guarantees strict descent before CG restart.
                self.apply_sym_demeaning(&mut e, &mut scratch.group_sums);
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                rho = self.compute_operator_residual(&e, scratch)?;
                scratch.p.copy_from_slice(&scratch.r);
                continue;
            }

            let alpha = rho / p_q;
            if !alpha.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HDFE CG encountered non-finite step size".to_owned(),
                ));
            }
            crate::view::axpy(-alpha, &scratch.p, &mut e)?;
            crate::view::axpy(-alpha, &scratch.q, &mut scratch.r)?;

            let rho_new = self.weighted_norm_sq(&scratch.r)?;
            if !rho_new.is_finite() {
                return Err(SoError::NumericalInstability(
                    "HDFE CG encountered non-finite residual norm".to_owned(),
                ));
            }

            let check_true_err =
                rho_new.sqrt() <= 0.1 * target || iter.is_multiple_of(25) || iter == self.max_iter;
            if check_true_err {
                last_err = self.max_group_mean_norm(&e, &mut scratch.group_sums);
                if last_err <= target {
                    return Ok((e, iter, last_err));
                }
                if rho_new.sqrt() <= 0.1 * target {
                    // Refresh CG residual recurrence from true operator residual.
                    rho = self.compute_operator_residual(&e, scratch)?;
                    scratch.p.copy_from_slice(&scratch.r);
                    continue;
                }
            }

            let beta = if rho > 0.0 { rho_new / rho } else { 0.0 };
            if !beta.is_finite() {
                rho = self.compute_operator_residual(&e, scratch)?;
                scratch.p.copy_from_slice(&scratch.r);
                continue;
            }
            crate::view::xpby(&scratch.r, beta, &mut scratch.p)?;
            rho = rho_new;
        }

        Err(SoError::ConvergenceFailure {
            algorithm: "HDFE CG-accelerated alternating projections".to_owned(),
            iterations: self.max_iter,
            detail: format!(
                "weighted group-mean residual {last_err:.3e} exceeded target {target:.3e}"
            ),
        })
    }

    fn resolve_parallel_workers(&self, n_cols: usize, par: Par) -> usize {
        if n_cols < 2 || self.n_active.saturating_mul(n_cols) < PARALLEL_WORK_THRESHOLD {
            return 1;
        }
        par.partition_budget().min(n_cols).max(1)
    }

    fn extract_and_demean_col(
        &self,
        c_idx: usize,
        col: &[f64],
        scratch: &mut CgScratch,
        y_active: &mut Vec<f64>,
    ) -> SoResult<DemeanedColumn> {
        if self.n_active == self.n_obs {
            for (orig_idx, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("col[{c_idx}]"),
                        index: orig_idx,
                    });
                }
            }
            self.demean_single_active(col, scratch)
        } else {
            y_active.clear();
            for &orig_idx in &self.active_indices {
                let v = col[orig_idx];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("col[{c_idx}]"),
                        index: orig_idx,
                    });
                }
                y_active.push(v);
            }
            self.demean_single_active(y_active, scratch)
        }
    }

    fn for_each_demeaned_slice_with_par<F>(
        &self,
        cols: &[&[f64]],
        par: Par,
        bounded_stream: bool,
        mut on_column: F,
    ) -> SoResult<()>
    where
        F: FnMut(usize, Vec<f64>, usize, f64) -> SoResult<()>,
    {
        for (c_idx, col) in cols.iter().enumerate() {
            if col.len() != self.n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("HdfeResult::demean_columns column {c_idx}"),
                    expected: self.n_obs,
                    actual: col.len(),
                });
            }
        }
        if cols.is_empty() {
            return Ok(());
        }

        let max_groups = self.group_counts.iter().copied().max().unwrap_or(0);
        let cg_vec_len = if self.n_fe_dims == 1 {
            0
        } else {
            self.n_active
        };
        let active_buf_cap = if self.n_active == self.n_obs {
            0
        } else {
            self.n_active
        };
        let workers = self.resolve_parallel_workers(cols.len(), par);

        if workers <= 1 {
            let mut scratch = CgScratch::new(cg_vec_len, max_groups);
            let mut y_active = Vec::with_capacity(active_buf_cap);
            for (c_idx, col) in cols.iter().enumerate() {
                let (res_col, iters, err) =
                    self.extract_and_demean_col(c_idx, col, &mut scratch, &mut y_active)?;
                on_column(c_idx, res_col, iters, err)?;
            }
            return Ok(());
        }

        // Allocate exactly one CgScratch (+ optional active-gather buffer) per worker
        // partition, never per column, and reuse them across streaming batches.
        let scratches: Vec<Mutex<(CgScratch, Vec<f64>)>> = (0..workers)
            .map(|_| {
                Mutex::new((
                    CgScratch::new(cg_vec_len, max_groups),
                    Vec::with_capacity(active_buf_cap),
                ))
            })
            .collect();

        let batch_size = if bounded_stream { workers } else { cols.len() };
        let mut batch_start = 0usize;
        while batch_start < cols.len() {
            let batch_end = (batch_start + batch_size).min(cols.len());
            let batch_cols = &cols[batch_start..batch_end];
            let batch_len = batch_cols.len();
            let batch_workers = workers.min(batch_len);

            let next_col = AtomicUsize::new(0);
            let first_err = AtomicUsize::new(usize::MAX);
            let slots: Vec<Mutex<Option<SoResult<DemeanedColumn>>>> =
                (0..batch_len).map(|_| Mutex::new(None)).collect();

            execute_chunks(par, batch_workers, 1, |start, _| {
                let mut guard = scratches[start]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let (scratch, y_active) = &mut *guard;
                loop {
                    let local_idx = next_col.fetch_add(1, Ordering::Relaxed);
                    if local_idx >= batch_len || local_idx >= first_err.load(Ordering::Relaxed) {
                        break;
                    }
                    let res = self.extract_and_demean_col(
                        batch_start + local_idx,
                        batch_cols[local_idx],
                        scratch,
                        y_active,
                    );
                    if res.is_err() {
                        first_err.fetch_min(local_idx, Ordering::Relaxed);
                    }
                    *slots[local_idx]
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(res);
                }
            });

            for (local_idx, slot_mutex) in slots.into_iter().enumerate() {
                let Some(col_res) = slot_mutex
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                else {
                    return Err(SoError::NumericalInstability(
                        "HDFE parallel column demeaning did not populate slot".to_owned(),
                    ));
                };
                let (res_col, iters, err) = col_res?;
                on_column(batch_start + local_idx, res_col, iters, err)?;
            }

            batch_start = batch_end;
        }

        Ok(())
    }

    fn demean_slices_with_par(
        &self,
        cols: &[&[f64]],
        par: Par,
    ) -> SoResult<(Vec<Vec<f64>>, Vec<usize>, f64)> {
        let mut demeaned = Vec::with_capacity(cols.len());
        let mut iterations = Vec::with_capacity(cols.len());
        let mut max_residual = 0.0_f64;
        self.for_each_demeaned_slice_with_par(cols, par, false, |_, res_col, iters, err| {
            demeaned.push(res_col);
            iterations.push(iters);
            max_residual = max_residual.max(err);
            Ok(())
        })?;
        Ok((demeaned, iterations, max_residual))
    }

    /// Demean each supplied column (length `self.n_obs`) against this prepared HDFE structure
    /// and stream each demeaned active-sample vector in deterministic `0..cols.len()` order
    /// to `on_column(col_idx, demeaned, iterations, residual)`.
    ///
    /// When `cols.len() >= 2` and `self.n_active * cols.len() >= 65_536` under a multi-threaded
    /// parallelism budget, columns are demeaned in bounded parallel batches of at most
    /// `min(threads, cols.len())` reusable per-worker CG scratch buffers while delivering
    /// bit-identical results and error ordering to single-threaded execution.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if any column length differs from `self.n_obs`,
    /// [`SoError::NonFiniteInput`] if any active observation is non-finite,
    /// [`SoError::ConvergenceFailure`] if CG fails to converge within `max_iter`, or any
    /// error returned by `on_column`.
    pub fn for_each_demeaned_slice<F>(&self, cols: &[&[f64]], on_column: F) -> SoResult<()>
    where
        F: FnMut(usize, Vec<f64>, usize, f64) -> SoResult<()>,
    {
        self.for_each_demeaned_slice_with_par(
            cols,
            crate::get_global_parallelism(),
            true,
            on_column,
        )
    }

    /// Demean all supplied columns (each of length `self.n_obs`) against the prepared
    /// fixed effects without cloning `self`.
    ///
    /// Returns `(demeaned_columns, iterations_per_column, max_residual)`, where each
    /// demeaned column has length `self.n_active`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if any column length differs from `self.n_obs`,
    /// [`SoError::NonFiniteInput`] if any active observation is non-finite, or
    /// [`SoError::ConvergenceFailure`] if CG fails to converge within `max_iter`.
    pub fn demean_slices(&self, cols: &[&[f64]]) -> SoResult<(Vec<Vec<f64>>, Vec<usize>, f64)> {
        self.demean_slices_with_par(cols, crate::get_global_parallelism())
    }

    /// Demean all supplied columns (each of length `self.n_obs`) against the prepared
    /// fixed effects.
    ///
    /// Returns demeaned columns over the retained active sample (`n_active` rows per column)
    /// together with iteration counts and the worst orthogonality residual.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if any column length differs from `self.n_obs`,
    /// [`SoError::NonFiniteInput`] if any active observation is non-finite, or
    /// [`SoError::ConvergenceFailure`] if CG fails to converge within `max_iter`.
    pub fn demean_columns(&self, cols: &[&[f64]]) -> SoResult<HdfeDemeanOutput> {
        let (demeaned, iterations, max_residual) = self.demean_slices(cols)?;
        Ok(HdfeDemeanOutput {
            info: self.clone(),
            demeaned,
            iterations,
            max_residual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decomp::ColPivQrSolver;
    use linearspan::{Col, Mat};

    /// Compute exact weighted projection residual y - D (D^T W D)^+ D^T W y via ColPivQr.
    fn exact_dummy_projection_residual(
        fe_groups: &[&[usize]],
        y: &[f64],
        weights: Option<&[f64]>,
    ) -> (Vec<f64>, usize) {
        let n = y.len();
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for grp in fe_groups {
            let mut levels: Vec<usize> = grp.to_vec();
            levels.sort_unstable();
            levels.dedup();
            for lvl in levels {
                cols.push(
                    grp.iter()
                        .map(|&g| if g == lvl { 1.0 } else { 0.0 })
                        .collect(),
                );
            }
        }
        let p = cols.len();
        let d_mat = Mat::from_fn(n, p, |i, j| cols[j][i]);
        let sqrt_w: Vec<f64> = match weights {
            Some(w) => w.iter().map(|&wi| wi.sqrt()).collect(),
            None => vec![1.0; n],
        };
        let d_weighted = Mat::from_fn(n, p, |i, j| sqrt_w[i] * d_mat[(i, j)]);
        let y_weighted = Col::from_fn(n, |i| sqrt_w[i] * y[i]);

        let qr = ColPivQrSolver::factor(d_weighted.as_ref(), Some(1e-12)).unwrap();
        let gamma = qr.solve_ls(y_weighted.as_ref()).unwrap();
        let fitted = crate::reference::product(d_mat.as_ref(), gamma.as_mat());
        let resid: Vec<f64> = (0..n).map(|i| y[i] - fitted[(i, 0)]).collect();
        (resid, qr.rank())
    }

    #[test]
    fn hdfe_one_way_weighted_matches_exact_dummy_projection() {
        let g0 = [10, 10, 10, 20, 20, 30, 30, 30];
        let y = [1.5, 2.3, -0.4, 5.1, 4.9, -2.0, 0.7, 1.2];
        let w = [1.0, 2.5, 0.5, 3.0, 1.0, 0.8, 1.2, 2.0];

        let spec = HdfeSpec::new(&[&g0])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        let (expected, exact_rank) = exact_dummy_projection_residual(&[&g0], &y, Some(&w));
        assert_eq!(out.info.absorbed_dof, exact_rank);
        assert_eq!(out.info.n_singletons_dropped, 0);
        assert_eq!(out.iterations[0], 1);
        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(expected.iter()).enumerate() {
            assert!((got - exp).abs() < 1e-12, "1-way mismatch at {i}");
        }
    }

    #[test]
    fn hdfe_two_way_disconnected_and_weighted_matches_exact_dummy_ols() {
        // Two disconnected mobility groups:
        // Block A: firms {0, 1} x workers {0, 1, 2}
        // Block B: firms {2, 3} x workers {3, 4}
        let firms = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 2, 3];
        let workers = [0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 3, 4];
        let y = [2.1, -1.3, 0.7, 3.4, 1.2, -0.5, 5.0, 2.2, 4.1, 1.8, 5.5, 2.9];
        let x = [
            0.5, 1.5, -0.2, 2.0, -1.0, 0.8, 1.1, -0.7, 0.3, 2.4, -0.4, 1.7,
        ];
        let w = [1.2, 0.8, 1.5, 2.0, 0.5, 1.0, 1.7, 0.9, 1.3, 2.1, 0.6, 1.4];

        let spec = HdfeSpec::new(&[&firms, &workers])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y, &x]).unwrap();

        let (exp_y, exact_rank) =
            exact_dummy_projection_residual(&[&firms, &workers], &y, Some(&w));
        let (exp_x, _) = exact_dummy_projection_residual(&[&firms, &workers], &x, Some(&w));

        assert_eq!(out.info.connected_components, 2);
        assert_eq!(out.info.group_counts, vec![4, 5]);
        assert_eq!(out.info.absorbed_dof, 4 + 5 - 2);
        assert_eq!(out.info.absorbed_dof, exact_rank);
        assert!(out.iterations[0] <= 20);

        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(exp_y.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "2-way y mismatch at {i}: {got} vs {exp}"
            );
        }
        for (i, (&got, &exp)) in out.demeaned[1].iter().zip(exp_x.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "2-way x mismatch at {i}: {got} vs {exp}"
            );
        }
    }

    #[test]
    fn hdfe_three_way_weighted_matches_exact_dummy_projection() {
        // 3-way unbalanced panel: firm (3) x worker (4) x year (3)
        let f = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 1, 2, 0, 1, 2];
        let g = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 2, 3, 0];
        let t = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 2, 0];
        let y: Vec<f64> = (0..f.len())
            .map(|i| ((i as f64) * 1.37).sin() * 3.0 + (f[i] as f64) - 0.5 * (t[i] as f64))
            .collect();
        let w: Vec<f64> = (0..f.len())
            .map(|i| 0.5 + ((i * 5) % 7) as f64 * 0.3)
            .collect();

        let spec = HdfeSpec::new(&[&f, &g, &t])
            .unwrap()
            .with_weights(&w)
            .unwrap()
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        let (expected, exact_rank) = exact_dummy_projection_residual(&[&f, &g, &t], &y, Some(&w));
        assert_eq!(out.info.absorbed_dof, exact_rank);
        for (i, (&got, &exp)) in out.demeaned[0].iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-11,
                "3-way mismatch at {i}: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn hdfe_cascading_singleton_pruning_correia_2015() {
        // Obs 0..3: core 2x2 block (firms 0,1 x workers 0,1)
        // Obs 4: firm 2, worker 2 -> firm 2 has size 2 (obs 4, 5), worker 2 has size 1 -> DROPPED in pass 1!
        // Obs 5: firm 2, worker 0 -> after obs 4 drops, firm 2 now has size 1 -> DROPPED in pass 2 (cascade)!
        let firms = [0, 0, 1, 1, 2, 2];
        let workers = [0, 1, 0, 1, 2, 0];
        let y = [1.0, 2.0, 3.0, 5.0, 100.0, -50.0];

        let spec = HdfeSpec::new(&[&firms, &workers])
            .unwrap()
            .with_drop_singletons(true)
            .with_tol(1e-12)
            .unwrap();
        let out = spec.demean_columns(&[&y]).unwrap();

        assert_eq!(out.info.n_obs, 6);
        assert_eq!(out.info.n_active, 4);
        assert_eq!(out.info.n_singletons_dropped, 2);
        assert_eq!(
            out.info.active_mask,
            vec![true, true, true, true, false, false]
        );
        assert_eq!(out.info.group_counts, vec![2, 2]);
        assert_eq!(out.info.connected_components, 1);
        assert_eq!(out.info.absorbed_dof, 3);

        // On core 2x2 [1, 2; 3, 5], exact double-demeaned residual is [+0.25, -0.25, -0.25, +0.25]
        let expected_core = [0.25, -0.25, -0.25, 0.25];
        for (&got, &exp) in out.demeaned[0].iter().zip(expected_core.iter()) {
            assert!((got - exp).abs() < 1e-12);
        }

        // Expanded column restores full length with 0.0 for dropped rows.
        let expanded = out.expand_column(0).unwrap();
        assert_eq!(expanded.len(), 6);
        assert_eq!(expanded[4], 0.0);
        assert_eq!(expanded[5], 0.0);
    }

    #[test]
    fn test_bug_h1_hdfe_scale_equivariance() {
        // Balanced 10 x 4 two-way panel (firm + year) matching the scale-equivariance probe.
        let n = 40usize;
        let firms: Vec<usize> = (0..n).map(|i| i / 4).collect();
        let years: Vec<usize> = (0..n).map(|i| i % 4).collect();
        let u_t = [-3.0, 1.0, -1.0, 3.0];
        let v_base: Vec<f64> = (0..n)
            .map(|i| {
                let f = firms[i] as f64;
                let t = years[i];
                let u_f = -2.0 + 4.0 * f / 9.0;
                0.8 * u_t[t] + 0.5 * u_f + 0.3 * ((i as f64) * 1.13).sin()
            })
            .collect();
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 3) % 5) as f64 * 0.4).collect();

        for use_weights in [false, true] {
            let w_opt = use_weights.then_some(weights.as_slice());
            let (oracle, exact_rank) =
                exact_dummy_projection_residual(&[&firms, &years], &v_base, w_opt);

            let mut spec = HdfeSpec::new(&[&firms, &years])
                .unwrap()
                .with_tol(1e-12)
                .unwrap();
            if let Some(w) = w_opt {
                spec = spec.with_weights(w).unwrap();
            }
            let hdfe = spec.prepare().unwrap();
            assert_eq!(hdfe.absorbed_dof, exact_rank);

            let mut base_iters = None;
            for &alpha in &[1e-15_f64, 1e-12, 1.0, 1e12, 1e-150, 1e150, 1e-250, 1e250] {
                let v_scaled: Vec<f64> = v_base.iter().map(|&x| alpha * x).collect();
                let (dem, iters, max_res) = hdfe.demean_slices(&[&v_scaled]).unwrap();
                assert!(max_res.is_finite());
                if (1e-15..=1e12).contains(&alpha) {
                    if let Some(expected_iters) = base_iters {
                        assert_eq!(
                            iters[0], expected_iters,
                            "CG iteration count must be scale-invariant across alpha={alpha:e}"
                        );
                    } else {
                        base_iters = Some(iters[0]);
                    }
                }
                let oracle_norm: f64 = oracle.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let mut max_rel_err = 0.0_f64;
                for (&got, &exp) in dem[0].iter().zip(oracle.iter()) {
                    let diff = (got - alpha * exp).abs() / (alpha.abs() * oracle_norm.max(1.0));
                    max_rel_err = max_rel_err.max(diff);
                }
                assert!(
                    max_rel_err <= 1e-11,
                    "HDFE scale equivariance failed at alpha={alpha:e}, weighted={use_weights}: max_rel_err={max_rel_err:.3e}"
                );
            }
        }
    }

    #[test]
    fn test_bug_h2_hdfe_subnormal_weight_guard() {
        let g = [0usize, 0, 1, 1];
        let w_subnormal = [1e-315_f64, 1e-315, 1.0, 1.0];
        for drop_singletons in [true, false] {
            let err = HdfeSpec::new(&[&g])
                .unwrap()
                .with_weights(&w_subnormal)
                .unwrap()
                .with_drop_singletons(drop_singletons)
                .prepare()
                .unwrap_err();
            match err {
                SoError::NumericalInstability(msg) => {
                    assert!(
                        msg.contains("underflowed reciprocal precision"),
                        "unexpected message: {msg}"
                    );
                }
                other => panic!("expected NumericalInstability, got {other:?}"),
            }
        }

        // Also guard reciprocal overflow on huge positive weights whose group sum overflows to +Inf.
        let w_overflow = [1e308_f64, 1e308, 1.0, 1.0];
        let err_ov = HdfeSpec::new(&[&g])
            .unwrap()
            .with_weights(&w_overflow)
            .unwrap()
            .prepare()
            .unwrap_err();
        assert!(matches!(err_ov, SoError::NumericalInstability(_)));
    }

    #[test]
    fn test_hdfe_u32_compact_groups_and_absorbed_dof_for_dims() {
        // 3-way unbalanced panel with 1 cascading singleton to test u32 compaction & dim-subset DOF.
        let f = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 99];
        let g = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0];
        let t = [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1];
        let y: Vec<f64> = (0..f.len()).map(|i| (i as f64) * 0.7 - 1.5).collect();

        let hdfe = HdfeSpec::new(&[&f, &g, &t])
            .unwrap()
            .with_tol(1e-12)
            .unwrap()
            .prepare()
            .unwrap();
        assert_eq!(hdfe.n_active, 12);
        assert_eq!(hdfe.n_singletons_dropped, 1);
        assert_eq!(hdfe.active_indices().len(), 12);
        assert_eq!(hdfe.tol(), 1e-12);
        assert!(hdfe.group_inv_weight_bounds().is_some());
        for dim in 0..3 {
            let ids = hdfe.compact_group_ids(dim).unwrap();
            assert_eq!(ids.len(), 12);
            assert!(ids.iter().all(|&id| (id as usize) < hdfe.group_counts[dim]));
        }
        assert!(hdfe.compact_group_ids(3).is_none());

        // Subset absorbed DOF must match fresh prepare on active slice with drop_singletons=false.
        assert_eq!(hdfe.absorbed_dof_for_dims(&[]).unwrap(), 0);
        assert_eq!(hdfe.absorbed_dof_for_dims(&[0]).unwrap(), 3);
        assert_eq!(hdfe.absorbed_dof_for_dims(&[1]).unwrap(), 2);
        assert_eq!(hdfe.absorbed_dof_for_dims(&[0, 1]).unwrap(), 3 + 2 - 1);
        assert_eq!(
            hdfe.absorbed_dof_for_dims(&[0, 1, 2]).unwrap(),
            hdfe.absorbed_dof
        );
        assert!(matches!(
            hdfe.absorbed_dof_for_dims(&[0, 0]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            hdfe.absorbed_dof_for_dims(&[3]),
            Err(SoError::InvalidInput(_))
        ));

        // Zero-clone demean_slices matches demean_columns bit-identically.
        let out_full = hdfe.demean_columns(&[&y]).unwrap();
        let (dem_raw, iters_raw, res_raw) = hdfe.demean_slices(&[&y]).unwrap();
        assert_eq!(dem_raw, out_full.demeaned);
        assert_eq!(iters_raw, out_full.iterations);
        assert_eq!(res_raw.to_bits(), out_full.max_residual.to_bits());
    }

    #[test]
    fn test_hdfe_proportional_weight_scale_invariance_and_norm_windows() {
        let n = 40usize;
        let firms: Vec<usize> = (0..n).map(|i| i / 4).collect();
        let years: Vec<usize> = (0..n).map(|i| i % 4).collect();
        let u_t = [-3.0, 1.0, -1.0, 3.0];
        let v_base: Vec<f64> = (0..n)
            .map(|i| {
                let f = firms[i] as f64;
                let u_f = -2.0 + 4.0 * f / 9.0;
                0.8 * u_t[years[i]] + 0.5 * u_f + 0.3 * ((i as f64) * 1.13).sin()
            })
            .collect();
        let w_base: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 3) % 5) as f64 * 0.4).collect();

        for heterogeneous in [false, true] {
            let w0: Vec<f64> = if heterogeneous {
                w_base.clone()
            } else {
                vec![1.0; n]
            };
            let (oracle, _) =
                exact_dummy_projection_residual(&[&firms, &years], &v_base, Some(&w0));
            let oracle_norm: f64 = oracle.iter().map(|&x| x * x).sum::<f64>().sqrt();

            for &c in &[1e-200_f64, 1e-165, 1.0, 1e160, 1e175, 1e200] {
                let wc: Vec<f64> = w0.iter().map(|&wi| c * wi).collect();
                let hdfe = HdfeSpec::new(&[&firms, &years])
                    .unwrap()
                    .with_weights(&wc)
                    .unwrap()
                    .with_tol(1e-12)
                    .unwrap()
                    .prepare()
                    .unwrap();

                // Raw caller-scale bounds stay on caller weight scale.
                let (min_inv, max_inv) = hdfe.group_inv_weight_bounds().unwrap();
                assert!(min_inv.is_finite() && max_inv.is_finite() && min_inv > 0.0);

                let (dem, _, max_res) = hdfe.demean_slices(&[&v_base]).unwrap();
                assert!(max_res.is_finite());

                let mut max_rel_err = 0.0_f64;
                for (&got, &exp) in dem[0].iter().zip(oracle.iter()) {
                    max_rel_err = max_rel_err.max((got - exp).abs() / oracle_norm.max(1.0));
                }
                assert!(
                    max_rel_err <= 1e-11,
                    "weight scale c={c:e} hetero={heterogeneous}: max_rel_err={max_rel_err:.3e}"
                );

                // Verify year-level weighted means are genuinely orthogonal (< 1e-11), ruling out
                // premature iteration-1 termination from (s*s) underflow.
                for t in 0..4 {
                    let mut num = 0.0_f64;
                    let mut den = 0.0_f64;
                    for i in 0..n {
                        if years[i] == t {
                            num += w0[i] * dem[0][i];
                            den += w0[i];
                        }
                    }
                    assert!(
                        (num / den).abs() <= 1e-11,
                        "c={c:e} hetero={heterogeneous} year {t} weighted mean = {}",
                        num / den
                    );
                }
            }
        }

        // Non-monotone norm crash windows inside max_abs in [1e-100, 1e100]:
        // (w = 1e-130, y ~ 1e-100) and (w = 1e130, y ~ 1e95).
        let (oracle_unw, _) = exact_dummy_projection_residual(&[&firms, &years], &v_base, None);
        let oracle_unw_norm: f64 = oracle_unw.iter().map(|&x| x * x).sum::<f64>().sqrt();
        for &(w_scale, y_scale) in &[(1e-130_f64, 1e-100_f64), (1e130_f64, 1e95_f64)] {
            let w_win = vec![w_scale; n];
            let y_win: Vec<f64> = v_base.iter().map(|&v| y_scale * v).collect();
            let hdfe = HdfeSpec::new(&[&firms, &years])
                .unwrap()
                .with_weights(&w_win)
                .unwrap()
                .with_tol(1e-12)
                .unwrap()
                .prepare()
                .unwrap();
            let (dem, _, max_res) = hdfe.demean_slices(&[&y_win]).unwrap();
            assert!(max_res.is_finite());
            let mut max_rel = 0.0_f64;
            for (&got, &exp) in dem[0].iter().zip(oracle_unw.iter()) {
                max_rel = max_rel.max((got - y_scale * exp).abs() / (y_scale * oracle_unw_norm));
            }
            assert!(
                max_rel <= 1e-11,
                "norm window w={w_scale:e}, y={y_scale:e}: max_rel={max_rel:.3e}"
            );
        }

        // Heterogeneous extreme weights where w_max = 1.0 skips global weight scaling, yet
        // unscaled weighted_dot(y, y) = 1e-200 * (1e-80)^2 = 0.0 requires y-rescaling.
        let g_het = [0usize, 0, 1, 1];
        let w_het = [1e-200_f64, 1.0, 1.0, 1.0];
        let y_het = [1e-80_f64, 0.0, 0.0, 0.0];
        let hdfe_het = HdfeSpec::new(&[&g_het])
            .unwrap()
            .with_weights(&w_het)
            .unwrap()
            .prepare()
            .unwrap();
        let (dem_het, _, _) = hdfe_het.demean_slices(&[&y_het]).unwrap();
        assert!(dem_het[0].iter().all(|v| v.is_finite()));
        assert!((dem_het[0][0] - 1e-80).abs() <= 1e-92);
        assert_eq!(dem_het[0][2], 0.0);
        assert_eq!(dem_het[0][3], 0.0);
    }

    #[test]
    fn test_hdfe_cg_converged_subnormal_residual_does_not_abort() {
        // Phase C #43 Finding #3 counterexample: O(1) input whose residual after dim-0
        // demeaning is ~1e-170 (so weighted squared residual < 2^-1075 underflows to 0.0).
        let unit = [0usize, 0, 1, 1, 2, 2];
        let time = [0usize, 1, 0, 1, 0, 1];
        let weights = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let y = [1.0, 1.0, -1.0, -1.0, 1e-170, -1e-170];
        let hdfe = HdfeSpec::new(&[&unit, &time])
            .unwrap()
            .with_weights(&weights)
            .unwrap()
            .with_tol(1e-12)
            .unwrap()
            .prepare()
            .unwrap();
        let (dem, _, max_res) = hdfe.demean_slices(&[&y]).unwrap();
        assert!(max_res.is_finite() && max_res <= 1e-12);
        assert!(dem[0].iter().all(|v| v.is_finite() && v.abs() <= 1e-12));

        // Direct check on weighted_dot and weighted_norm_sq with subnormal-product vectors.
        let tiny = [1e-170_f64; 6];
        assert_eq!(hdfe.weighted_norm_sq(&tiny).unwrap(), 0.0);
        assert_eq!(hdfe.weighted_dot(&tiny, &tiny).unwrap(), 0.0);
    }

    /// Independent raw-label weighted group-mean orthogonality norm $\max_g \|P_g e\|_W / \|y\|_W$
    /// computed directly from raw FE labels without reusing any `HdfeResult` helper or scratch.
    fn independent_relative_orthogonality_error(
        raw_fe_groups: &[&[usize]],
        active_mask: &[bool],
        orig_col: &[f64],
        demeaned_active: &[f64],
        weights: Option<&[f64]>,
    ) -> f64 {
        let mut max_abs = 0.0_f64;
        for (&is_active, &v) in active_mask.iter().zip(orig_col.iter()) {
            if is_active {
                max_abs = max_abs.max(v.abs());
            }
        }
        if max_abs == 0.0 {
            return 0.0;
        }

        let mut y_norm_sq = 0.0_f64;
        for (i, (&is_active, &v)) in active_mask.iter().zip(orig_col.iter()).enumerate() {
            if is_active {
                let w = weights.map_or(1.0, |ws| ws[i]);
                let vs = v / max_abs;
                y_norm_sq += w * vs * vs;
            }
        }
        let y_norm = y_norm_sq.sqrt();
        if y_norm == 0.0 {
            return 0.0;
        }

        let mut max_orth = 0.0_f64;
        for grp in raw_fe_groups {
            let mut sums: HashMap<usize, (f64, f64)> = HashMap::new();
            let mut active_pos = 0usize;
            for (i, (&is_active, &label)) in active_mask.iter().zip(grp.iter()).enumerate() {
                if !is_active {
                    continue;
                }
                let w = weights.map_or(1.0, |ws| ws[i]);
                let es = demeaned_active[active_pos] / max_abs;
                active_pos += 1;
                let entry = sums.entry(label).or_insert((0.0, 0.0));
                entry.0 += w * es;
                entry.1 += w;
            }
            let mut dim_norm_sq = 0.0_f64;
            for &(w_sum_e, w_sum) in sums.values() {
                let mean = w_sum_e / w_sum;
                dim_norm_sq += mean * w_sum_e;
            }
            max_orth = max_orth.max(dim_norm_sq.sqrt());
        }
        max_orth / y_norm
    }

    fn assert_cols_bit_identical(lhs: &[Vec<f64>], rhs: &[Vec<f64>]) {
        assert_eq!(lhs.len(), rhs.len());
        for (c, (col_a, col_b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            assert_eq!(col_a.len(), col_b.len(), "col {c} length mismatch");
            for (i, (&va, &vb)) in col_a.iter().zip(col_b.iter()).enumerate() {
                assert_eq!(va.to_bits(), vb.to_bits(), "bit drift in col {c} row {i}");
            }
        }
    }

    #[test]
    fn test_hdfe_parallel_2way_20k_1t_4t_bit_identical_and_guards() -> SoResult<()> {
        let n_ent = 500usize;
        let n_time = 50usize;
        let n_core = 19_996usize;
        let n_obs = n_core + 4;
        let p = 8usize;
        let tol = 1e-12_f64;

        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        // Connected unbalanced 2-way panel (500 x 50, n_core = 19,996) plus 4 cascading
        // singletons (2 pruned in pass 1, 2 pruned in pass 2).
        let mut fe1 = Vec::with_capacity(n_obs);
        let mut fe2 = Vec::with_capacity(n_obs);
        for k in 0..n_ent {
            fe1.push(k);
            fe2.push(k % n_time);
            fe1.push(k);
            fe2.push((k + 1) % n_time);
        }
        for _ in (2 * n_ent)..n_core {
            let e = ((next_u64() % 250) + (next_u64() % 251)) as usize;
            let t = (next_u64() % (n_time as u64)) as usize;
            fe1.push(e);
            fe2.push(t);
        }
        // Cascading singletons: time 9000/9001 have count 1 -> drop pass 1 -> entities
        // 10000/10001 fall to count 1 -> drop pass 2.
        fe1.extend_from_slice(&[10_000, 10_000, 10_001, 10_001]);
        fe2.extend_from_slice(&[9_000, 0, 9_001, 1]);

        let u_ent: Vec<f64> = (0..n_ent)
            .map(|e| ((e as f64) * 0.37).sin() * 2.5)
            .collect();
        let u_time: Vec<f64> = (0..n_time)
            .map(|t| ((t as f64) * 0.71).cos() * 1.5)
            .collect();

        let mut next_unit = || -> f64 {
            let bits = next_u64() >> 11;
            let u = (bits as f64) * (1.0 / ((1_u64 << 53) as f64));
            2.0 * u - 1.0
        };

        let mut cols_owned: Vec<Vec<f64>> = Vec::with_capacity(p);
        for c in 0..5 {
            let mut col = Vec::with_capacity(n_obs);
            for (&g1, &g2) in fe1.iter().zip(fe2.iter()) {
                let fe_e = if g1 < n_ent { u_ent[g1] } else { 10.0 };
                let fe_t = if g2 < n_time { u_time[g2] } else { -10.0 };
                let val =
                    (c as f64 + 1.0) * 0.4 * fe_e + (5.0 - c as f64) * 0.3 * fe_t + next_unit();
                col.push(val);
            }
            cols_owned.push(col);
        }
        // Col 5: +1e7 constant shift of Col 0.
        cols_owned.push(cols_owned[0].iter().map(|&v| v + 1.0e7).collect());
        // Col 6: extreme small scale 1e-140 of Col 1.
        cols_owned.push(cols_owned[1].iter().map(|&v| 1.0e-140 * v).collect());
        // Col 7: extreme large scale 1e140 of Col 2.
        cols_owned.push(cols_owned[2].iter().map(|&v| 1.0e140 * v).collect());

        let col_refs: Vec<&[f64]> = cols_owned.iter().map(Vec::as_slice).collect();
        let hdfe = HdfeSpec::new(&[&fe1, &fe2])?.with_tol(tol)?.prepare()?;

        // Verify exact Correia cascading singleton pruning and bipartite connected-component DOF.
        assert_eq!(hdfe.n_obs, n_obs);
        assert_eq!(hdfe.n_active, n_core);
        assert_eq!(hdfe.n_singletons_dropped, 4);
        assert_eq!(hdfe.group_counts.as_slice(), &[n_ent, n_time]);
        assert_eq!(hdfe.connected_components, 1);
        assert_eq!(hdfe.absorbed_dof, n_ent + n_time - 1);
        assert!(hdfe.active_mask[..n_core].iter().all(|&a| a));
        assert!(hdfe.active_mask[n_core..].iter().all(|&a| !a));

        // 1. 1T vs 4T bit-identical parity on demean_slices (work = 19,996 * 8 = 159,968 >= 65,536).
        let (dem_1t, iters_1t, res_1t) = hdfe.demean_slices_with_par(&col_refs, Par::Seq)?;
        let (dem_4t, iters_4t, res_4t) = hdfe.demean_slices_with_par(&col_refs, Par::Threads(4))?;
        assert_eq!(dem_1t.len(), p);
        assert_eq!(iters_1t, iters_4t);
        assert_eq!(res_1t.to_bits(), res_4t.to_bits());
        assert_cols_bit_identical(&dem_1t, &dem_4t);

        // 2. Bounded-batch streaming `for_each_demeaned_slice` parity (full 8 cols and 5-col tail).
        for slice_len in [p, 5] {
            let sub_refs = &col_refs[..slice_len];
            let mut order_1t = Vec::with_capacity(slice_len);
            let mut stream_1t = Vec::with_capacity(slice_len);
            hdfe.for_each_demeaned_slice_with_par(
                sub_refs,
                Par::Seq,
                true,
                |idx, col, iters, err| {
                    order_1t.push((idx, iters, err.to_bits()));
                    stream_1t.push(col);
                    Ok(())
                },
            )?;
            let mut order_4t = Vec::with_capacity(slice_len);
            let mut stream_4t = Vec::with_capacity(slice_len);
            hdfe.for_each_demeaned_slice_with_par(
                sub_refs,
                Par::Threads(4),
                true,
                |idx, col, iters, err| {
                    order_4t.push((idx, iters, err.to_bits()));
                    stream_4t.push(col);
                    Ok(())
                },
            )?;
            assert_eq!(order_1t, order_4t);
            for (c, entry) in order_4t.iter().enumerate() {
                assert_eq!(entry.0, c);
            }
            assert_cols_bit_identical(&stream_1t, &stream_4t);
            assert_cols_bit_identical(&stream_4t, &dem_1t[..slice_len]);
        }

        // 3. Public default entry points match 1T bit-identically.
        let (dem_pub, iters_pub, res_pub) = hdfe.demean_slices(&col_refs)?;
        assert_eq!(iters_pub, iters_1t);
        assert_eq!(res_pub.to_bits(), res_1t.to_bits());
        assert_cols_bit_identical(&dem_pub, &dem_1t);

        // 4. Independent non-homologous orthogonality <= tol on all 8 columns, plus shift/scale guards.
        for (c, (&orig, dem_col)) in col_refs.iter().zip(dem_4t.iter()).enumerate() {
            let rel_orth = independent_relative_orthogonality_error(
                &[&fe1, &fe2],
                &hdfe.active_mask,
                orig,
                dem_col,
                None,
            );
            assert!(
                rel_orth <= 1.05 * tol,
                "col {c} independent orthogonality residual {rel_orth:.3e} exceeded tol {tol:.3e}"
            );
        }

        // Shift guard (+1e7 on Col 5 vs Col 0).
        let diff_shift_sq: f64 = dem_4t[5]
            .iter()
            .zip(dem_4t[0].iter())
            .map(|(&a, &b)| {
                let d = a - b;
                d * d
            })
            .sum();
        let norm0 = crate::l2_norm(&dem_4t[0]);
        let y5_norm = crate::l2_norm(&cols_owned[5][..n_core]);
        assert!(
            diff_shift_sq.sqrt() / norm0 <= 1e-3 && diff_shift_sq.sqrt() / y5_norm <= 1e-9,
            "+1e7 shift invariance drift too large: rel_base={:.3e}, rel_y5={:.3e}",
            diff_shift_sq.sqrt() / norm0,
            diff_shift_sq.sqrt() / y5_norm
        );

        // Scale equivariance guards (1e-140 on Col 6 vs Col 1; 1e140 on Col 7 vs Col 2).
        let norm1 = crate::l2_norm(&dem_4t[1]);
        let max_small_rel = dem_4t[6]
            .iter()
            .zip(dem_4t[1].iter())
            .map(|(&got, &base)| (got / 1.0e-140 - base).abs() / norm1)
            .fold(0.0_f64, f64::max);
        assert!(
            max_small_rel <= 1e-10,
            "1e-140 scale equivariance drift: {max_small_rel:.3e}"
        );

        let norm2 = crate::l2_norm(&dem_4t[2]);
        let max_large_rel = dem_4t[7]
            .iter()
            .zip(dem_4t[2].iter())
            .map(|(&got, &base)| (got / 1.0e140 - base).abs() / norm2)
            .fold(0.0_f64, f64::max);
        assert!(
            max_large_rel <= 1e-10,
            "1e140 scale equivariance drift: {max_large_rel:.3e}"
        );

        // 5. Full-active zero-copy path (n_active == n_obs) & weighted 2-way 1T == 4T parity.
        let fe1_core = &fe1[..n_core];
        let fe2_core = &fe2[..n_core];
        let weights_core: Vec<f64> = (0..n_core)
            .map(|i| 0.5 + ((i * 7) % 11) as f64 * 0.25)
            .collect();
        let core_refs: Vec<&[f64]> = cols_owned.iter().map(|c| &c[..n_core]).collect();
        let hdfe_w = HdfeSpec::new(&[fe1_core, fe2_core])?
            .with_weights(&weights_core)?
            .with_tol(tol)?
            .prepare()?;
        assert_eq!(hdfe_w.n_active, hdfe_w.n_obs);
        let (wdem_1t, witers_1t, wres_1t) = hdfe_w.demean_slices_with_par(&core_refs, Par::Seq)?;
        let (wdem_4t, witers_4t, wres_4t) =
            hdfe_w.demean_slices_with_par(&core_refs, Par::Threads(4))?;
        assert_eq!(witers_1t, witers_4t);
        assert_eq!(wres_1t.to_bits(), wres_4t.to_bits());
        assert_cols_bit_identical(&wdem_1t, &wdem_4t);
        for (c, (&orig, dem_col)) in core_refs.iter().zip(wdem_4t.iter()).enumerate() {
            let rel_orth_w = independent_relative_orthogonality_error(
                &[fe1_core, fe2_core],
                &hdfe_w.active_mask,
                orig,
                dem_col,
                Some(&weights_core),
            );
            assert!(
                rel_orth_w <= 1.05 * tol,
                "weighted col {c} orthogonality residual {rel_orth_w:.3e} > tol"
            );
        }

        // 6. 1-way FE parallel parity (zero-length CG vector scratch path).
        let hdfe_1w = HdfeSpec::new(&[fe1_core])?.with_tol(tol)?.prepare()?;
        let (d1w_1t, i1w_1t, r1w_1t) = hdfe_1w.demean_slices_with_par(&core_refs, Par::Seq)?;
        let (d1w_4t, i1w_4t, r1w_4t) =
            hdfe_1w.demean_slices_with_par(&core_refs, Par::Threads(4))?;
        assert_eq!(i1w_1t, i1w_4t);
        assert_eq!(r1w_1t.to_bits(), r1w_4t.to_bits());
        assert_cols_bit_identical(&d1w_1t, &d1w_4t);

        // 7. Direct LUT vs HashMap label compaction parity (sparse huge labels > MAX_DIRECT_LUT_SPAN).
        let fe1_sparse: Vec<usize> = fe1.iter().map(|&v| v * 1_000_000 + 13).collect();
        let fe2_sparse: Vec<usize> = fe2.iter().map(|&v| v * 1_000_000 + 29).collect();
        let hdfe_sparse = HdfeSpec::new(&[&fe1_sparse, &fe2_sparse])?
            .with_tol(tol)?
            .prepare()?;
        assert_eq!(hdfe_sparse.n_active, hdfe.n_active);
        assert_eq!(hdfe_sparse.n_singletons_dropped, hdfe.n_singletons_dropped);
        assert_eq!(hdfe_sparse.active_mask, hdfe.active_mask);
        assert_eq!(hdfe_sparse.group_counts, hdfe.group_counts);
        assert_eq!(hdfe_sparse.absorbed_dof, hdfe.absorbed_dof);
        assert_eq!(hdfe_sparse.compact_group_ids(0), hdfe.compact_group_ids(0));
        assert_eq!(hdfe_sparse.compact_group_ids(1), hdfe.compact_group_ids(1));
        let (dem_sparse, iters_sparse, res_sparse) =
            hdfe_sparse.demean_slices_with_par(&col_refs, Par::Threads(4))?;
        assert_eq!(iters_sparse, iters_1t);
        assert_eq!(res_sparse.to_bits(), res_1t.to_bits());
        assert_cols_bit_identical(&dem_sparse, &dem_1t);

        // 8. Deterministic 1T == 4T error ordering when multiple columns contain non-finite entries.
        let mut bad_col2 = cols_owned[2].clone();
        let mut bad_col5 = cols_owned[5].clone();
        bad_col2[17] = f64::NAN;
        bad_col5[3] = f64::INFINITY;
        let bad_refs = [
            col_refs[0],
            col_refs[1],
            bad_col2.as_slice(),
            col_refs[3],
            col_refs[4],
            bad_col5.as_slice(),
            col_refs[6],
            col_refs[7],
        ];
        let mut seen_1t = Vec::new();
        let err_1t =
            hdfe.for_each_demeaned_slice_with_par(&bad_refs, Par::Seq, true, |idx, _, _, _| {
                seen_1t.push(idx);
                Ok(())
            });
        let mut seen_4t = Vec::new();
        let err_4t = hdfe.for_each_demeaned_slice_with_par(
            &bad_refs,
            Par::Threads(4),
            true,
            |idx, _, _, _| {
                seen_4t.push(idx);
                Ok(())
            },
        );
        let expected_err = Err(SoError::NonFiniteInput {
            name: "col[2]".to_owned(),
            index: 17,
        });
        assert_eq!(err_1t, expected_err);
        assert_eq!(err_4t, expected_err);
        assert_eq!(seen_1t.as_slice(), &[0, 1]);
        assert_eq!(seen_4t.as_slice(), &[0, 1]);

        // 9. Outer Rayon nesting guard preserves bit-identical output inside a Rayon worker.
        #[cfg(feature = "rayon")]
        {
            let (nested_dem, nested_iters, nested_res) =
                rayon::join(|| hdfe.demean_slices(&col_refs), || ()).0?;
            assert_eq!(nested_iters, iters_1t);
            assert_eq!(nested_res.to_bits(), res_1t.to_bits());
            assert_cols_bit_identical(&nested_dem, &dem_1t);
        }

        Ok(())
    }

    #[test]
    fn hdfe_frequency_singleton_and_zero_weight_rules() -> SoResult<()> {
        // Group 0: rows 0, 1 (fw=2, 1 => sum=3)
        // Group 1: row 2 alone (fw=3 => sum=3, NOT a singleton under Frequency, IS a singleton under Analytic)
        // Group 2: row 3 (fw=1) + row 4 (fw=0 dead row) => active sum=1, IS a singleton under both
        let fe = [0usize, 0, 1, 2, 2];
        let fw = Weights::frequency(vec![2.0, 1.0, 3.0, 1.0, 0.0])?;
        let prep_freq = HdfeSpec::new(&[&fe])?.with_typed_weights(&fw)?.prepare()?;
        assert_eq!(prep_freq.weight_kind(), WeightKind::Frequency);
        assert_eq!(prep_freq.n_active, 3);
        assert_eq!(prep_freq.n_singletons_dropped, 1);
        assert_eq!(prep_freq.active_mask, vec![true, true, true, false, false]);
        assert_eq!(prep_freq.absorbed_dof, 2);

        let aw = Weights::analytic(vec![2.0, 1.0, 3.0, 1.0, 0.0])?;
        let prep_aw = HdfeSpec::new(&[&fe])?.with_typed_weights(&aw)?.prepare()?;
        assert_eq!(prep_aw.weight_kind(), WeightKind::Analytic);
        assert_eq!(prep_aw.n_active, 2);
        assert_eq!(prep_aw.n_singletons_dropped, 2);
        assert_eq!(prep_aw.active_mask, vec![true, true, false, false, false]);
        assert_eq!(prep_aw.absorbed_dof, 1);
        Ok(())
    }
}
