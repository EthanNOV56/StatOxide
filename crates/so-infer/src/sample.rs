//! Root sampling context ([`Sample`]) and explicit row selections ([`Rows`]).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, OnceLock};

use so_core::{SoError, SoResult, TableView};

/// Dense zero-based one-way cluster index aligned to root unit order.
#[derive(Clone)]
pub(crate) struct ClusterIndex {
    pub(crate) codes: Box<[usize]>,
    pub(crate) n_clusters: usize,
}

/// Compact storage for root timestamps avoiding 400 KB allocations on regular ascending axes.
#[derive(Clone)]
enum TimeAxisTimestamps {
    Regular {
        start: i64,
        step: i128,
        len: usize,
        materialized: OnceLock<Box<[i64]>>,
    },
    Explicit(Box<[i64]>),
}

impl TimeAxisTimestamps {
    #[inline]
    fn as_slice(&self) -> &[i64] {
        match self {
            Self::Explicit(slice) => slice,
            Self::Regular {
                start,
                step,
                len,
                materialized,
            } => materialized.get_or_init(|| {
                let mut v = Vec::with_capacity(*len);
                let mut cur = i128::from(*start);
                for _ in 0..*len {
                    v.push(cur as i64);
                    cur += *step;
                }
                v.into_boxed_slice()
            }),
        }
    }
}

/// Cached chronological time-axis index aligned to root sample order.
#[derive(Clone)]
pub(crate) struct TimeAxisIndex {
    timestamps: TimeAxisTimestamps,
    /// Stable chronological permutation `t -> root_idx` sorting by `timestamps[root_idx]`.
    /// `None` denotes the identity order `0..n` (timestamps already strictly ascending).
    pub(crate) sorted_root_order: Option<Box<[usize]>>,
    /// `true` iff at least two root units share the same timestamp.
    pub(crate) has_duplicates: bool,
    /// `true` iff there are `n_periods >= 2` distinct timestamps with constant positive step.
    pub(crate) is_regular_distinct_grid: bool,
    /// Dense chronological period code `0..n_periods` aligned to root unit order.
    /// `None` denotes the identity mapping `root_idx -> root_idx`.
    pub(crate) period_codes: Option<Box<[usize]>>,
    /// Number of distinct calendar timestamps $T_{\text{distinct}}$.
    pub(crate) n_periods: usize,
}

impl TimeAxisIndex {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[i64] {
        self.timestamps.as_slice()
    }

    #[inline]
    pub(crate) fn regular_identity_step(&self) -> Option<i128> {
        match &self.timestamps {
            TimeAxisTimestamps::Regular { step, .. } => Some(*step),
            TimeAxisTimestamps::Explicit(_) => None,
        }
    }

    fn build(timestamps: &[i64]) -> Self {
        let n = timestamps.len();

        // Fast O(n) zero-sort, zero-allocation path for strictly increasing timestamps.
        if n == 0 {
            return Self {
                timestamps: TimeAxisTimestamps::Explicit(Box::new([])),
                sorted_root_order: None,
                has_duplicates: false,
                is_regular_distinct_grid: false,
                period_codes: None,
                n_periods: 0,
            };
        }
        let mut strictly_increasing = true;
        let mut first_step: Option<i128> = None;
        let mut all_steps_equal = true;
        let mut prev = timestamps[0];
        for &cur in &timestamps[1..] {
            if cur <= prev {
                strictly_increasing = false;
                break;
            }
            let step = i128::from(cur) - i128::from(prev);
            match first_step {
                None => first_step = Some(step),
                Some(expected) if step != expected => all_steps_equal = false,
                Some(_) => {}
            }
            prev = cur;
        }
        if strictly_increasing {
            let is_regular_distinct_grid =
                n >= 2 && all_steps_equal && first_step.is_some_and(|s| s > 0);
            let ts_storage = if is_regular_distinct_grid && let Some(step) = first_step {
                TimeAxisTimestamps::Regular {
                    start: timestamps[0],
                    step,
                    len: n,
                    materialized: OnceLock::new(),
                }
            } else {
                TimeAxisTimestamps::Explicit(timestamps.to_vec().into_boxed_slice())
            };
            return Self {
                timestamps: ts_storage,
                sorted_root_order: None,
                has_duplicates: false,
                is_regular_distinct_grid,
                period_codes: None,
                n_periods: n,
            };
        }

        let mut sorted_root_order: Vec<usize> = (0..n).collect();
        sorted_root_order.sort_by_key(|&r| timestamps[r]);

        let mut period_codes = vec![0usize; n];
        let mut has_duplicates = false;
        let mut n_periods = 0usize;
        let mut first_step: Option<i128> = None;
        let mut all_steps_equal = true;

        if let Some(&first_root) = sorted_root_order.first() {
            let mut prev_ts = timestamps[first_root];
            period_codes[first_root] = 0;
            n_periods = 1;

            for &root_idx in &sorted_root_order[1..] {
                let ts = timestamps[root_idx];
                if ts == prev_ts {
                    has_duplicates = true;
                    period_codes[root_idx] = n_periods - 1;
                } else {
                    let step = i128::from(ts) - i128::from(prev_ts);
                    match first_step {
                        None => {
                            if step <= 0 {
                                all_steps_equal = false;
                            }
                            first_step = Some(step);
                        }
                        Some(expected) => {
                            if step != expected {
                                all_steps_equal = false;
                            }
                        }
                    }
                    period_codes[root_idx] = n_periods;
                    n_periods += 1;
                    prev_ts = ts;
                }
            }
        }

        let is_regular_distinct_grid =
            n_periods >= 2 && all_steps_equal && first_step.is_some_and(|s| s > 0);

        Self {
            timestamps: TimeAxisTimestamps::Explicit(timestamps.to_vec().into_boxed_slice()),
            sorted_root_order: Some(sorted_root_order.into_boxed_slice()),
            has_duplicates,
            is_regular_distinct_grid,
            period_codes: Some(period_codes.into_boxed_slice()),
            n_periods,
        }
    }
}

/// Compact root unit-ID storage eliminating HashMap overhead on contiguous/sorted unit axes.
#[derive(Clone)]
enum UnitIdStorage {
    /// Strictly contiguous unit IDs `start, start + 1, ..., start + len - 1` (zero heap, O(1) lookup).
    Contiguous { start: i64, len: usize },
    /// Strictly ascending unique unit IDs (`ids[i - 1] < ids[i]`; zero HashMap, O(log n) lookup).
    Sorted(Box<[i64]>),
    /// Arbitrary-order unique unit IDs backed by a `HashMap`.
    Hashed {
        ids: Box<[i64]>,
        id_to_root: HashMap<i64, usize>,
    },
}

impl UnitIdStorage {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Contiguous { len, .. } => *len,
            Self::Sorted(ids) | Self::Hashed { ids, .. } => ids.len(),
        }
    }

    #[inline]
    fn lookup(&self, id: i64) -> Option<usize> {
        match self {
            Self::Contiguous { start, len } => {
                if id < *start {
                    return None;
                }
                let diff = id.abs_diff(*start);
                let idx = usize::try_from(diff).ok()?;
                (idx < *len).then_some(idx)
            }
            Self::Sorted(ids) => ids.binary_search(&id).ok(),
            Self::Hashed { id_to_root, .. } => id_to_root.get(&id).copied(),
        }
    }

    #[inline]
    fn id_at(&self, root_idx: usize) -> Option<i64> {
        match self {
            Self::Contiguous { start, len } => {
                if root_idx >= *len {
                    return None;
                }
                Some(start.wrapping_add_unsigned(root_idx as u64))
            }
            Self::Sorted(ids) | Self::Hashed { ids, .. } => ids.get(root_idx).copied(),
        }
    }

    fn build(unit_ids: &[i64]) -> SoResult<Self> {
        let n = unit_ids.len();
        let first = unit_ids[0];
        let mut is_contiguous = true;
        let mut is_strictly_increasing = true;
        let mut prev = first;
        for (idx, &id) in unit_ids.iter().enumerate().skip(1) {
            if id <= prev {
                if id == prev {
                    return Err(SoError::InvalidInput(format!(
                        "Sample::new: duplicate unit id at indices {} and {idx}",
                        idx - 1
                    )));
                }
                is_strictly_increasing = false;
                is_contiguous = false;
                break;
            }
            if is_contiguous && prev.checked_add(1) != Some(id) {
                is_contiguous = false;
            }
            prev = id;
        }
        if is_contiguous {
            return Ok(Self::Contiguous {
                start: first,
                len: n,
            });
        }
        if is_strictly_increasing {
            return Ok(Self::Sorted(unit_ids.to_vec().into_boxed_slice()));
        }

        let mut id_to_root = HashMap::with_capacity(n);
        for (idx, &id) in unit_ids.iter().enumerate() {
            if let Some(prev_idx) = id_to_root.insert(id, idx) {
                return Err(SoError::InvalidInput(format!(
                    "Sample::new: duplicate unit id at indices {prev_idx} and {idx}"
                )));
            }
        }
        Ok(Self::Hashed {
            ids: unit_ids.to_vec().into_boxed_slice(),
            id_to_root,
        })
    }
}

/// Immutable root sample backing storage; allocation address defines private root identity.
#[derive(Clone)]
pub(crate) struct SampleInner {
    unit_ids: UnitIdStorage,
    clusters: Option<ClusterIndex>,
    clusters2: Option<ClusterIndex>,
    clusters_inter: Option<ClusterIndex>,
    time_axis: Option<TimeAxisIndex>,
}

impl SampleInner {
    #[inline]
    pub(crate) fn n_units(&self) -> usize {
        self.unit_ids.len()
    }

    #[inline]
    pub(crate) fn lookup_root(&self, id: i64) -> Option<usize> {
        self.unit_ids.lookup(id)
    }

    #[inline]
    pub(crate) fn clusters(&self) -> Option<&ClusterIndex> {
        self.clusters.as_ref()
    }

    #[inline]
    pub(crate) fn n_clusters(&self) -> Option<usize> {
        self.clusters.as_ref().map(|c| c.n_clusters)
    }

    #[inline]
    pub(crate) fn second_clusters(&self) -> Option<&ClusterIndex> {
        self.clusters2.as_ref()
    }

    #[inline]
    pub(crate) fn n_second_clusters(&self) -> Option<usize> {
        self.clusters2.as_ref().map(|c| c.n_clusters)
    }

    #[inline]
    pub(crate) fn cluster_intersections(&self) -> Option<&ClusterIndex> {
        self.clusters_inter.as_ref()
    }

    #[inline]
    pub(crate) fn n_cluster_intersections(&self) -> Option<usize> {
        self.clusters_inter.as_ref().map(|c| c.n_clusters)
    }

    #[inline]
    pub(crate) fn time_axis(&self) -> Option<&[i64]> {
        self.time_axis.as_ref().map(TimeAxisIndex::as_slice)
    }

    #[inline]
    pub(crate) fn time_axis_index(&self) -> Option<&TimeAxisIndex> {
        self.time_axis.as_ref()
    }

    pub(crate) fn count_clusters_in_index(
        clusters: &ClusterIndex,
        root_indices: impl IntoIterator<Item = usize>,
    ) -> usize {
        let g = clusters.n_clusters;
        if g <= 64 {
            let mut mask = 0_u64;
            for r in root_indices {
                if let Some(&code) = clusters.codes.get(r) {
                    mask |= 1_u64 << code;
                }
            }
            return mask.count_ones() as usize;
        }
        let mut seen = vec![0_u64; g.div_ceil(64)];
        let mut count = 0usize;
        for r in root_indices {
            if let Some(&code) = clusters.codes.get(r) {
                let word_idx = code / 64;
                let bit = 1_u64 << (code % 64);
                if let Some(word) = seen.get_mut(word_idx)
                    && (*word & bit) == 0
                {
                    *word |= bit;
                    count += 1;
                }
            }
        }
        count
    }

    /// Count the number of distinct primary root clusters represented among `root_indices`.
    pub(crate) fn count_clusters_in_indices(
        &self,
        root_indices: impl IntoIterator<Item = usize>,
    ) -> Option<usize> {
        let clusters = self.clusters.as_ref()?;
        Some(Self::count_clusters_in_index(clusters, root_indices))
    }

    /// Count the number of distinct secondary root clusters represented among `root_indices`.
    pub(crate) fn count_second_clusters_in_indices(
        &self,
        root_indices: impl IntoIterator<Item = usize>,
    ) -> Option<usize> {
        let clusters = self.clusters2.as_ref()?;
        Some(Self::count_clusters_in_index(clusters, root_indices))
    }

    /// Count the number of distinct `(c1, c2)` intersection cells represented among `root_indices`.
    pub(crate) fn count_cluster_intersections_in_indices(
        &self,
        root_indices: impl IntoIterator<Item = usize>,
    ) -> Option<usize> {
        let clusters = self.clusters_inter.as_ref()?;
        Some(Self::count_clusters_in_index(clusters, root_indices))
    }
}

/// Root sampling frame owning unique unit identifiers and optional one-way cluster labels.
///
/// Cloning a [`Sample`] is $O(1)$ and preserves its private root identity. Calling
/// [`Sample::new`] again with identical keys creates an independent root that cannot
/// be combined with estimates from the first sample.
#[derive(Clone)]
pub struct Sample {
    inner: Arc<SampleInner>,
}

impl fmt::Debug for Sample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sample")
            .field("n_units", &self.n_units())
            .field("n_clusters", &self.n_clusters())
            .field("n_second_clusters", &self.n_second_clusters())
            .field("n_cluster_intersections", &self.n_cluster_intersections())
            .field("has_time_axis", &self.has_time_axis())
            .finish()
    }
}

impl Sample {
    /// Construct a validated root [`Sample`] from unique integer unit IDs and optional
    /// root-aligned one-way cluster labels.
    ///
    /// Cluster labels are deterministically mapped to dense codes `0..G` in first-appearance
    /// order so bijective relabeling of cluster identifiers preserves CR0 reductions bit-for-bit.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `unit_ids` is empty,
    /// [`SoError::DimensionMismatch`] if `cluster_ids` has a different length from `unit_ids`,
    /// or [`SoError::InvalidInput`] if `unit_ids` contains duplicate keys.
    pub fn new(unit_ids: &[i64], cluster_ids: Option<&[i64]>) -> SoResult<Self> {
        let n = unit_ids.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "Sample::new requires at least 1 unit".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if let Some(cids) = cluster_ids
            && cids.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "Sample::new cluster_ids".to_owned(),
                expected: n,
                actual: cids.len(),
            });
        }

        let unit_id_storage = UnitIdStorage::build(unit_ids)?;

        let clusters = cluster_ids.map(|cids| {
            let mut label_to_code: HashMap<i64, usize> = HashMap::new();
            let mut codes = Vec::with_capacity(n);
            for &label in cids {
                let next_code = label_to_code.len();
                let code = *label_to_code.entry(label).or_insert(next_code);
                codes.push(code);
            }
            let n_clusters = label_to_code.len();
            ClusterIndex {
                codes: codes.into_boxed_slice(),
                n_clusters,
            }
        });

        Ok(Self {
            inner: Arc::new(SampleInner {
                unit_ids: unit_id_storage,
                clusters,
                clusters2: None,
                clusters_inter: None,
                time_axis: None,
            }),
        })
    }

    /// Attach a second root-aligned cluster axis (for Cameron–Gelbach–Miller two-way
    /// clustering) and precompute exact relabeling-invariant `(c1, c2)` intersection codes.
    ///
    /// This is a **root-construction builder** returning a fresh [`Sample`] root identity
    /// (distinct from any previously cloned [`Sample`] or derived [`Rows`] handles). Chain
    /// `Sample::new(ids, Some(c1))?.with_second_cluster(c2)?` before deriving [`Rows`] or
    /// [`crate::Estimate`] handles.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no primary `cluster_ids` were provided on
    /// [`Sample::new`], or [`SoError::DimensionMismatch`] if `cluster2_ids.len() != self.n_units()`.
    pub fn with_second_cluster(self, cluster2_ids: &[i64]) -> SoResult<Self> {
        let Some(ref primary) = self.inner.clusters else {
            return Err(SoError::InvalidInput(
                "Sample::with_second_cluster requires primary cluster_ids on Sample::new"
                    .to_owned(),
            ));
        };
        let n = self.n_units();
        if cluster2_ids.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "Sample::with_second_cluster".to_owned(),
                expected: n,
                actual: cluster2_ids.len(),
            });
        }

        let mut label2_to_code: HashMap<i64, usize> = HashMap::new();
        let mut codes2 = Vec::with_capacity(n);
        for &label in cluster2_ids {
            let next_code = label2_to_code.len();
            let code = *label2_to_code.entry(label).or_insert(next_code);
            codes2.push(code);
        }
        let n_clusters2 = label2_to_code.len();

        let g1 = primary.n_clusters;
        let mut codes_inter = Vec::with_capacity(n);
        let n_inter =
            if let Some(table_len) = g1.checked_mul(n_clusters2).filter(|&len| len <= 1_000_000) {
                let mut pair_table = vec![usize::MAX; table_len];
                let mut next_code = 0usize;
                for (&c1, &c2) in primary.codes.iter().zip(codes2.iter()) {
                    let slot = &mut pair_table[c1 * n_clusters2 + c2];
                    let code = if *slot == usize::MAX {
                        let assigned = next_code;
                        next_code += 1;
                        *slot = assigned;
                        assigned
                    } else {
                        *slot
                    };
                    codes_inter.push(code);
                }
                next_code
            } else {
                let mut pair_to_code: HashMap<(usize, usize), usize> = HashMap::with_capacity(n);
                for (&c1, &c2) in primary.codes.iter().zip(codes2.iter()) {
                    let next_code = pair_to_code.len();
                    let code = *pair_to_code.entry((c1, c2)).or_insert(next_code);
                    codes_inter.push(code);
                }
                pair_to_code.len()
            };

        let mut inner = match Arc::try_unwrap(self.inner) {
            Ok(owned) => owned,
            Err(shared) => (*shared).clone(),
        };
        inner.clusters2 = Some(ClusterIndex {
            codes: codes2.into_boxed_slice(),
            n_clusters: n_clusters2,
        });
        inner.clusters_inter = Some(ClusterIndex {
            codes: codes_inter.into_boxed_slice(),
            n_clusters: n_inter,
        });
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Return `true` if a second cluster axis was attached via [`Sample::with_second_cluster`].
    #[inline]
    #[must_use]
    pub fn has_second_cluster(&self) -> bool {
        self.inner.clusters2.is_some()
    }

    /// Return the number of distinct second-axis clusters $G_2$, if attached.
    #[inline]
    #[must_use]
    pub fn n_second_clusters(&self) -> Option<usize> {
        self.inner.n_second_clusters()
    }

    /// Return the number of distinct `(c1, c2)` intersection cells $G_{12}$, if a second
    /// cluster axis was attached.
    #[inline]
    #[must_use]
    pub fn n_cluster_intersections(&self) -> Option<usize> {
        self.inner.n_cluster_intersections()
    }

    /// Attach an explicit integer timestamp axis (e.g. epoch seconds/days or regular
    /// period index) aligned 1-to-1 with root sample units `0..self.n_units()`.
    ///
    /// This is a **root-construction builder** that returns a fresh [`Sample`] root
    /// identity (distinct from any previously cloned [`Sample`] or derived [`Rows`]
    /// handles). Chain `Sample::new(...)?.with_time_axis(...)` before deriving [`Rows`]
    /// or [`crate::Estimate`] handles so all downstream objects share the same nominal
    /// root sample. Regularity and strict monotonicity are validated on the selected
    /// [`Rows`] when constructing a time-block [`crate::ResamplingPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `timestamps.len() != self.n_units()`.
    pub fn with_time_axis(self, timestamps: &[i64]) -> SoResult<Self> {
        let expected = self.n_units();
        if timestamps.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "Sample::with_time_axis".to_owned(),
                expected,
                actual: timestamps.len(),
            });
        }
        let mut inner = match Arc::try_unwrap(self.inner) {
            Ok(owned) => owned,
            Err(shared) => (*shared).clone(),
        };
        inner.time_axis = Some(TimeAxisIndex::build(timestamps));
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Return the root-aligned integer timestamp axis if one was attached via
    /// [`Sample::with_time_axis`].
    #[inline]
    #[must_use]
    pub fn time_axis(&self) -> Option<&[i64]> {
        self.inner.time_axis()
    }

    /// Return `true` if a timestamp axis was attached via [`Sample::with_time_axis`].
    #[inline]
    #[must_use]
    pub fn has_time_axis(&self) -> bool {
        self.inner.time_axis_index().is_some()
    }

    /// Return the total number of unique units $N$ in this root sample.
    #[inline]
    #[must_use]
    pub fn n_units(&self) -> usize {
        self.inner.n_units()
    }

    /// Return `true` if one-way cluster labels were supplied for this root sample.
    #[inline]
    #[must_use]
    pub fn has_clusters(&self) -> bool {
        self.inner.clusters.is_some()
    }

    /// Return the number of distinct clusters in the root sample, if cluster labels exist.
    #[inline]
    #[must_use]
    pub fn n_clusters(&self) -> Option<usize> {
        self.inner.n_clusters()
    }

    /// Return `true` if `self` and `other` share the exact same root sample identity.
    #[inline]
    #[must_use]
    pub fn same_root(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Return a zero-allocation [`Rows`] selection covering all root units in root order.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> Rows {
        Rows {
            sample: Arc::clone(&self.inner),
            order: RowOrder::Identity,
        }
    }

    /// Select and optionally reorder a subset of unique, known units by their integer IDs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any unit ID is unknown or duplicated in `unit_ids`.
    pub fn select(&self, unit_ids: &[i64]) -> SoResult<Rows> {
        let n_root = self.inner.n_units();
        let m = unit_ids.len();
        let mut indices = Vec::with_capacity(m);

        if m <= n_root / 16 {
            let mut seen = HashSet::with_capacity(m);
            for (pos, &id) in unit_ids.iter().enumerate() {
                let Some(root_idx) = self.inner.lookup_root(id) else {
                    return Err(SoError::InvalidInput(format!(
                        "Sample::select: unknown unit id at local index {pos}"
                    )));
                };
                if !seen.insert(root_idx) {
                    return Err(SoError::InvalidInput(format!(
                        "Sample::select: duplicate unit id at local index {pos}"
                    )));
                }
                indices.push(root_idx);
            }
        } else {
            let mut seen = vec![0_u64; n_root.div_ceil(64)];
            for (pos, &id) in unit_ids.iter().enumerate() {
                let Some(root_idx) = self.inner.lookup_root(id) else {
                    return Err(SoError::InvalidInput(format!(
                        "Sample::select: unknown unit id at local index {pos}"
                    )));
                };
                let word_idx = root_idx / 64;
                let bit = 1_u64 << (root_idx % 64);
                if let Some(word) = seen.get_mut(word_idx) {
                    if (*word & bit) != 0 {
                        return Err(SoError::InvalidInput(format!(
                            "Sample::select: duplicate unit id at local index {pos}"
                        )));
                    }
                    *word |= bit;
                }
                indices.push(root_idx);
            }
        }

        Ok(Rows {
            sample: Arc::clone(&self.inner),
            order: RowOrder::Mapped(Arc::from(indices)),
        })
    }
}

/// Internal local-to-root index map carried by [`Rows`].
#[derive(Clone)]
pub(crate) enum RowOrder {
    /// Identity mapping `local_idx == root_idx` for `0..N` (zero allocation).
    Identity,
    /// Explicit local-to-root mapping `local_idx -> indices[local_idx]`.
    Mapped(Arc<[usize]>),
}

/// Verified row selection and ordering handle attached to a single root [`Sample`].
#[derive(Clone)]
pub struct Rows {
    pub(crate) sample: Arc<SampleInner>,
    pub(crate) order: RowOrder,
}

impl fmt::Debug for Rows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rows")
            .field("len", &self.len())
            .field("n_root", &self.n_root())
            .finish()
    }
}

impl Rows {
    /// Return the number of selected rows in local order.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.order {
            RowOrder::Identity => self.sample.n_units(),
            RowOrder::Mapped(indices) => indices.len(),
        }
    }

    /// Return `true` if no rows are selected.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the total number of units $N$ in the underlying root sample.
    #[inline]
    #[must_use]
    pub fn n_root(&self) -> usize {
        self.sample.n_units()
    }

    /// Return `true` if `self` and `other` belong to the exact same root sample.
    #[inline]
    #[must_use]
    pub fn same_root(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.sample, &other.sample)
    }

    /// Return `true` if `self` and `other` share the exact same root sample, have the exact
    /// same length, and map every local position `0..self.len()` to the identical root index.
    #[must_use]
    pub fn same_selection(&self, other: &Self) -> bool {
        if !self.same_root(other) {
            return false;
        }
        match (&self.order, &other.order) {
            (RowOrder::Identity, RowOrder::Identity) => true,
            (RowOrder::Mapped(a), RowOrder::Mapped(b)) => {
                Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref()
            }
            (RowOrder::Identity, RowOrder::Mapped(mapped))
            | (RowOrder::Mapped(mapped), RowOrder::Identity) => {
                mapped.len() == self.sample.n_units()
                    && mapped
                        .iter()
                        .enumerate()
                        .all(|(pos, &root_idx)| pos == root_idx)
            }
        }
    }

    /// Compose a Boolean mask with this selection, preserving the relative order of kept rows.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `mask.len() != self.len()`.
    pub fn filter(&self, mask: &[bool]) -> SoResult<Self> {
        let expected = self.len();
        if mask.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "Rows::filter mask".to_owned(),
                expected,
                actual: mask.len(),
            });
        }

        let kept: Vec<usize> = match &self.order {
            RowOrder::Identity => mask
                .iter()
                .enumerate()
                .filter_map(|(root_idx, &keep)| keep.then_some(root_idx))
                .collect(),
            RowOrder::Mapped(indices) => indices
                .iter()
                .copied()
                .zip(mask.iter())
                .filter_map(|(root_idx, &keep)| keep.then_some(root_idx))
                .collect(),
        };

        Ok(Self {
            sample: Arc::clone(&self.sample),
            order: RowOrder::Mapped(Arc::from(kept)),
        })
    }

    /// Verify that the root [`Sample`] carries an attached [`Sample::with_time_axis`], that this
    /// selection contains at least 2 observations, and that its local row order forms a strictly
    /// increasing regular calendar grid ($\tau_k - \tau_{k-1} \equiv \Delta\tau > 0$ for all
    /// $k = 1, \dots, m - 1$), returning the constant positive timestamp step $\Delta\tau$ as `u64`.
    ///
    /// Uses 128-bit signed differences (`i128`) internally so full-range `i64` timestamps
    /// (including `[i64::MIN, i64::MAX]`, step `u64::MAX`) never overflow, while exposing zero
    /// raw unit IDs or raw timestamps.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if no `TimeAxis` is attached or if timestamps in local
    /// `Rows` order are non-increasing, duplicated, or irregularly spaced, or
    /// [`SoError::InsufficientObservations`] if `self.len() < 2`.
    pub fn validate_regular_time_axis(&self) -> SoResult<u64> {
        let Some(ta) = self.sample.time_axis_index() else {
            return Err(SoError::InvalidInput(
                "regular time axis requires a Sample with an explicit TimeAxis; cross-sectional Sample rejected"
                    .to_owned(),
            ));
        };
        let m = self.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "Rows::validate_regular_time_axis".to_owned(),
                required: 2,
                actual: m,
            });
        }
        if matches!(self.order, RowOrder::Identity)
            && let Some(step) = ta.regular_identity_step()
        {
            return u64::try_from(step).map_err(|_| {
                SoError::InvalidInput(format!("regular time axis step {step} exceeds u64::MAX"))
            });
        }
        let root_ts = ta.as_slice();
        let ts_at = |local_idx: usize| -> i64 {
            match &self.order {
                RowOrder::Identity => root_ts[local_idx],
                RowOrder::Mapped(indices) => root_ts[indices[local_idx]],
            }
        };
        let step = i128::from(ts_at(1)) - i128::from(ts_at(0));
        if step == 0 {
            return Err(SoError::InvalidInput(
                "regular 1D time axis detected duplicate timestamp at local index 1; use ResamplingPlan::panel_time_block for multi-unit panel or repeated cross-section resampling"
                    .to_owned(),
            ));
        }
        if step < 0 {
            return Err(SoError::InvalidInput(format!(
                "regular time axis requires strictly increasing timestamps; scrambled timestamp at local index 1 (step={step})"
            )));
        }
        for k in 2..m {
            let dk = i128::from(ts_at(k)) - i128::from(ts_at(k - 1));
            if dk == 0 {
                return Err(SoError::InvalidInput(format!(
                    "regular 1D time axis detected duplicate timestamp at local index {k}; use ResamplingPlan::panel_time_block for multi-unit panel or repeated cross-section resampling"
                )));
            }
            if dk < 0 {
                return Err(SoError::InvalidInput(format!(
                    "regular time axis detected scrambled timestamp at local index {k} (step={dk})"
                )));
            }
            if dk != step {
                return Err(SoError::InvalidInput(format!(
                    "regular time axis detected gapped spacing at local index {k}: expected regular step {step}, got {dk}"
                )));
            }
        }
        u64::try_from(step).map_err(|_| {
            SoError::InvalidInput(format!("regular time axis step {step} exceeds u64::MAX"))
        })
    }

    /// Group this selection's local rows by distinct chronological timestamps into compressed
    /// CSR period buckets `(offsets, members, n_periods)`, requiring an attached `TimeAxis`
    /// with at least 2 distinct calendar periods separated by a constant positive `i128` step.
    ///
    /// Within each chronological period $t \in \{0, \dots, T - 1\}$, `members[offsets[t]..offsets[t + 1]]`
    /// lists local row indices in ascending local order.
    pub(crate) fn group_regular_time_periods(&self) -> SoResult<(Vec<usize>, Vec<usize>, usize)> {
        let Some(root_ts) = self.sample.time_axis() else {
            return Err(SoError::InvalidInput(
                "PanelTimeBlock resampling plan requires a Sample with an explicit TimeAxis; cross-sectional Sample rejected"
                    .to_owned(),
            ));
        };
        let m = self.len();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "ResamplingPlan::panel_time_block".to_owned(),
                required: 2,
                actual: m,
            });
        }
        let mut pairs: Vec<(i64, usize)> = Vec::with_capacity(m);
        match &self.order {
            RowOrder::Identity => {
                for (local_row, &ts) in root_ts.iter().enumerate() {
                    pairs.push((ts, local_row));
                }
            }
            RowOrder::Mapped(indices) => {
                for (local_row, &root_idx) in indices.iter().enumerate() {
                    pairs.push((root_ts[root_idx], local_row));
                }
            }
        }
        // Stable sort groups identical timestamps while keeping local rows ascending per period.
        pairs.sort_by_key(|&(ts, _)| ts);

        let mut offsets = Vec::new();
        let mut members = Vec::with_capacity(m);
        offsets.push(0);

        let mut prev_ts = pairs[0].0;
        let mut first_step: Option<i128> = None;
        let mut n_periods = 1usize;
        members.push(pairs[0].1);

        for &(ts, local_row) in &pairs[1..] {
            if ts != prev_ts {
                let step = i128::from(ts) - i128::from(prev_ts);
                match first_step {
                    None => {
                        if step <= 0 {
                            return Err(SoError::InvalidInput(format!(
                                "PanelTimeBlock requires strictly increasing distinct timestamps (step={step})"
                            )));
                        }
                        first_step = Some(step);
                    }
                    Some(expected) => {
                        if step != expected {
                            return Err(SoError::InvalidInput(format!(
                                "PanelTimeBlock detected gapped calendar spacing at period {n_periods}: expected regular step {expected}, got {step}"
                            )));
                        }
                    }
                }
                offsets.push(members.len());
                prev_ts = ts;
                n_periods += 1;
            }
            members.push(local_row);
        }
        offsets.push(members.len());

        if n_periods < 2 {
            return Err(SoError::InsufficientObservations {
                context: "ResamplingPlan::panel_time_block distinct time periods".to_owned(),
                required: 2,
                actual: n_periods,
            });
        }
        Ok((offsets, members, n_periods))
    }

    /// Map every row of `subgroup` (in `subgroup`'s local order) to its local row index
    /// within `self` (`0..self.len()`), rejecting cross-root selections or units absent
    /// from `self`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `subgroup` belongs to a different root [`Sample`]
    /// or contains any unit not present in `self`, or [`SoError::InsufficientObservations`] if
    /// `subgroup` is empty.
    pub fn map_subgroup_to_local(&self, subgroup: &Self) -> SoResult<Vec<usize>> {
        if !self.same_root(subgroup) {
            return Err(SoError::InvalidInput(
                "subgroup rows do not belong to the same root Sample as the frame Rows".to_owned(),
            ));
        }
        let sub_len = subgroup.len();
        if sub_len == 0 {
            return Err(SoError::InsufficientObservations {
                context: "subgroup rows".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        match &self.order {
            RowOrder::Identity => {
                let mapped = match &subgroup.order {
                    RowOrder::Identity => (0..sub_len).collect(),
                    RowOrder::Mapped(sub_roots) => sub_roots.to_vec(),
                };
                Ok(mapped)
            }
            RowOrder::Mapped(frame_roots) => {
                let mut root_to_frame = HashMap::with_capacity(frame_roots.len());
                for (frame_pos, &root_idx) in frame_roots.iter().enumerate() {
                    root_to_frame.insert(root_idx, frame_pos);
                }
                let mut out = Vec::with_capacity(sub_len);
                match &subgroup.order {
                    RowOrder::Identity => {
                        for root_idx in 0..sub_len {
                            let Some(&frame_pos) = root_to_frame.get(&root_idx) else {
                                return Err(SoError::InvalidInput(format!(
                                    "subgroup rows are not a subset of frame Rows (missing unit at subgroup position {root_idx})"
                                )));
                            };
                            out.push(frame_pos);
                        }
                    }
                    RowOrder::Mapped(sub_roots) => {
                        for (sub_pos, &root_idx) in sub_roots.iter().enumerate() {
                            let Some(&frame_pos) = root_to_frame.get(&root_idx) else {
                                return Err(SoError::InvalidInput(format!(
                                    "subgroup rows are not a subset of frame Rows (missing unit at subgroup position {sub_pos})"
                                )));
                            };
                            out.push(frame_pos);
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// Return the total number of distinct clusters $G_{\text{root}}$ in the root sample
    /// as a workspace upper bound for [`Rows::cluster_codes`], or `None` if no cluster labels
    /// were configured.
    ///
    /// Note that a subset selection may touch strictly fewer than `root_n_clusters()` clusters.
    #[inline]
    #[must_use]
    pub fn root_n_clusters(&self) -> Option<usize> {
        self.sample.n_clusters()
    }

    /// Return a read-only exact-size iterator yielding the dense zero-based root cluster code
    /// (`< root_n_clusters()`) for every local position in this selection's exact row order,
    /// or `None` if the root sample has no cluster labels.
    ///
    /// Never exposes raw unit IDs, raw cluster labels, or private root tokens.
    #[must_use]
    pub fn cluster_codes(&self) -> Option<RowsClusterCodes<'_>> {
        let codes = self.sample.clusters()?.codes.as_ref();
        Some(self.codes_iter_for(codes))
    }

    /// Return the total number of distinct second-axis clusters $G_{2,\text{root}}$ in the root
    /// sample, or `None` if no second cluster axis was attached.
    #[inline]
    #[must_use]
    pub fn root_n_second_clusters(&self) -> Option<usize> {
        self.sample.n_second_clusters()
    }

    /// Return a read-only exact-size iterator yielding the dense zero-based root second-axis
    /// cluster code (`< root_n_second_clusters()`) in this selection's exact row order.
    #[must_use]
    pub fn second_cluster_codes(&self) -> Option<RowsClusterCodes<'_>> {
        let codes = self.sample.second_clusters()?.codes.as_ref();
        Some(self.codes_iter_for(codes))
    }

    /// Return the total number of distinct `(c1, c2)` intersection cells $G_{12,\text{root}}$
    /// in the root sample, or `None` if no second cluster axis was attached.
    #[inline]
    #[must_use]
    pub fn root_n_cluster_intersections(&self) -> Option<usize> {
        self.sample.n_cluster_intersections()
    }

    /// Return a read-only exact-size iterator yielding the dense zero-based root `(c1, c2)`
    /// intersection code (`< root_n_cluster_intersections()`) in this selection's exact row order.
    #[must_use]
    pub fn cluster_intersection_codes(&self) -> Option<RowsClusterCodes<'_>> {
        let codes = self.sample.cluster_intersections()?.codes.as_ref();
        Some(self.codes_iter_for(codes))
    }

    #[inline]
    fn codes_iter_for<'a>(&'a self, codes: &'a [usize]) -> RowsClusterCodes<'a> {
        match &self.order {
            RowOrder::Identity => RowsClusterCodes {
                root_codes: codes,
                order: ClusterCodesOrder::Identity {
                    pos: 0,
                    len: codes.len(),
                },
            },
            RowOrder::Mapped(indices) => RowsClusterCodes {
                root_codes: codes,
                order: ClusterCodesOrder::Mapped { indices, pos: 0 },
            },
        }
    }

    /// Compose an explicit local index list (such as `so_formula::DesignMatrix::kept_rows`)
    /// onto this selection, preserving exact row lineage and rejecting out-of-bounds or
    /// duplicate local indices.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any local index is `>= self.len()` or duplicated.
    pub fn select_local_indices(&self, local_indices: &[usize]) -> SoResult<Self> {
        let m = self.len();
        let mut seen = vec![0_u64; m.div_ceil(64)];
        let mut kept = Vec::with_capacity(local_indices.len());
        for (pos, &loc) in local_indices.iter().enumerate() {
            if loc >= m {
                return Err(SoError::InvalidInput(format!(
                    "Rows::select_local_indices: local index {loc} at position {pos} out of bounds for {m} row(s)"
                )));
            }
            let word_idx = loc / 64;
            let bit = 1_u64 << (loc % 64);
            if let Some(word) = seen.get_mut(word_idx) {
                if (*word & bit) != 0 {
                    return Err(SoError::InvalidInput(format!(
                        "Rows::select_local_indices: duplicate local index {loc} at position {pos}"
                    )));
                }
                *word |= bit;
            }
            let root_idx = match &self.order {
                RowOrder::Identity => loc,
                RowOrder::Mapped(indices) => indices[loc],
            };
            kept.push(root_idx);
        }
        Ok(Self {
            sample: Arc::clone(&self.sample),
            order: RowOrder::Mapped(Arc::from(kept)),
        })
    }

    /// Map arbitrary-multiplicity unit identifiers (such as counting-process episode subject IDs)
    /// to their unique local positions `0..self.len()` within this [`Rows`] selection without
    /// exposing raw root unit identifiers.
    ///
    /// Unlike [`Sample::select`], duplicate IDs in `unit_ids` are permitted and map to the same
    /// local index.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any identifier in `unit_ids` does not belong to this
    /// [`Rows`] selection.
    pub fn map_unit_ids_to_local(&self, unit_ids: &[i64]) -> SoResult<Vec<usize>> {
        if unit_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(unit_ids.len());
        match &self.order {
            RowOrder::Identity => {
                for (pos, &id) in unit_ids.iter().enumerate() {
                    let Some(root_idx) = self.sample.lookup_root(id) else {
                        return Err(SoError::InvalidInput(format!(
                            "Rows::map_unit_ids_to_local: unknown unit id at index {pos}"
                        )));
                    };
                    out.push(root_idx);
                }
            }
            RowOrder::Mapped(indices) => {
                let mut root_to_local = HashMap::with_capacity(indices.len());
                for (local_pos, &root_idx) in indices.iter().enumerate() {
                    root_to_local.insert(root_idx, local_pos);
                }
                for (pos, &id) in unit_ids.iter().enumerate() {
                    let Some(root_idx) = self.sample.lookup_root(id) else {
                        return Err(SoError::InvalidInput(format!(
                            "Rows::map_unit_ids_to_local: unknown unit id at index {pos}"
                        )));
                    };
                    let Some(&local_pos) = root_to_local.get(&root_idx) else {
                        return Err(SoError::InvalidInput(format!(
                            "Rows::map_unit_ids_to_local: unit id at index {pos} is not present in this Rows selection"
                        )));
                    };
                    out.push(local_pos);
                }
            }
        }
        Ok(out)
    }

    /// Verify that `unit_col` in `table` is an `i64` column matching this selection's exact
    /// length and local unit ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `table.nrows() != self.len()`, or
    /// [`SoError::InvalidInput`] if `unit_col` is missing, non-`i64`, or mismatched at any row.
    pub fn verify_table_ids(&self, table: &TableView<'_>, unit_col: &str) -> SoResult<()> {
        if table.nrows() != self.len() {
            return Err(SoError::DimensionMismatch {
                context: format!("Rows::verify_table_ids table `{unit_col}`"),
                expected: self.len(),
                actual: table.nrows(),
            });
        }
        let ids = table.i64_column(unit_col)?;
        self.verify_unit_ids(ids)
    }

    /// Verify that `unit_ids` matches this selection's exact length and local row ordering.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `unit_ids.len() != self.len()`, or
    /// [`SoError::InvalidInput`] if any position differs from the root sample's unit ID.
    pub fn verify_unit_ids(&self, unit_ids: &[i64]) -> SoResult<()> {
        let expected = self.len();
        if unit_ids.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: "Rows::verify_unit_ids".to_owned(),
                expected,
                actual: unit_ids.len(),
            });
        }

        match &self.order {
            RowOrder::Identity => match &self.sample.unit_ids {
                UnitIdStorage::Contiguous { start, .. } => {
                    for (pos, &actual) in unit_ids.iter().enumerate() {
                        let expected_id = start.wrapping_add_unsigned(pos as u64);
                        if actual != expected_id {
                            return Err(SoError::InvalidInput(format!(
                                "Rows::verify_unit_ids: unit id mismatch at local index {pos}"
                            )));
                        }
                    }
                }
                UnitIdStorage::Sorted(ids) | UnitIdStorage::Hashed { ids, .. } => {
                    for (pos, (&actual, &root_id)) in unit_ids.iter().zip(ids.iter()).enumerate() {
                        if actual != root_id {
                            return Err(SoError::InvalidInput(format!(
                                "Rows::verify_unit_ids: unit id mismatch at local index {pos}"
                            )));
                        }
                    }
                }
            },
            RowOrder::Mapped(indices) => {
                for (pos, (&actual, &root_idx)) in unit_ids.iter().zip(indices.iter()).enumerate() {
                    let Some(root_id) = self.sample.unit_ids.id_at(root_idx) else {
                        return Err(SoError::InvalidInput(format!(
                            "Rows::verify_unit_ids: invalid root index at local index {pos}"
                        )));
                    };
                    if actual != root_id {
                        return Err(SoError::InvalidInput(format!(
                            "Rows::verify_unit_ids: unit id mismatch at local index {pos}"
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

enum ClusterCodesOrder<'a> {
    Identity { pos: usize, len: usize },
    Mapped { indices: &'a [usize], pos: usize },
}

/// Read-only iterator over dense root cluster codes aligned to a [`Rows`] selection's local order.
pub struct RowsClusterCodes<'a> {
    root_codes: &'a [usize],
    order: ClusterCodesOrder<'a>,
}

impl Iterator for RowsClusterCodes<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        match &mut self.order {
            ClusterCodesOrder::Identity { pos, len } => {
                if *pos >= *len {
                    return None;
                }
                let code = self.root_codes[*pos];
                *pos += 1;
                Some(code)
            }
            ClusterCodesOrder::Mapped { indices, pos } => {
                let &root_idx = indices.get(*pos)?;
                *pos += 1;
                self.root_codes.get(root_idx).copied()
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for RowsClusterCodes<'_> {
    #[inline]
    fn len(&self) -> usize {
        match &self.order {
            ClusterCodesOrder::Identity { pos, len } => len.saturating_sub(*pos),
            ClusterCodesOrder::Mapped { indices, pos } => indices.len().saturating_sub(*pos),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_cluster_count_and_both_select_duplicate_paths() {
        let n = 200usize;
        let ids: Vec<i64> = (0..n).map(|i| (i as i64) * 2 + 1).collect();
        let clusters: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        assert_eq!(sample.n_clusters(), Some(100));

        // Small subset branch (m <= n / 16): 4 rows spanning 4 distinct clusters.
        let small_ids = [ids[0], ids[1], ids[65], ids[99]];
        let small_rows = sample.select(&small_ids).unwrap();
        assert_eq!(small_rows.len(), 4);
        assert_eq!(
            sample.inner.count_clusters_in_indices([0, 1, 65, 99]),
            Some(4)
        );
        assert!(matches!(
            sample.select(&[ids[0], ids[1], ids[0]]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            sample.select(&[ids[0], -999]),
            Err(SoError::InvalidInput(_))
        ));

        // Large subset branch (m > n / 16): 140 rows spanning 70 clusters (2 rows per cluster).
        let large_ids: Vec<i64> = (0..70).flat_map(|c| [ids[c], ids[c + 100]]).collect();
        let large_rows = sample.select(&large_ids).unwrap();
        assert_eq!(large_rows.len(), 140);
        assert_eq!(
            sample
                .inner
                .count_clusters_in_indices((0..70).flat_map(|c| [c, c + 100])),
            Some(70)
        );

        let mut dup_large = large_ids.clone();
        dup_large[139] = large_ids[0];
        assert!(matches!(
            sample.select(&dup_large),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn rows_cluster_codes_select_local_indices_and_verify_table_ids() {
        use so_core::{ColumnView, TableView};

        let ids = [101, 102, 103, 104, 105, 106];
        let clusters = [8, 8, 2, 2, 7, 7];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        assert_eq!(sample.rows().root_n_clusters(), Some(3));

        // Full identity order: codes follow first-seen cluster codes [0, 0, 1, 1, 2, 2].
        let full_codes: Vec<usize> = sample.rows().cluster_codes().unwrap().collect();
        assert_eq!(full_codes, vec![0, 0, 1, 1, 2, 2]);

        // Unclustered sample yields None.
        let unclustered = Sample::new(&ids, None).unwrap();
        assert_eq!(unclustered.rows().root_n_clusters(), None);
        assert!(unclustered.rows().cluster_codes().is_none());

        // Shuffled selection -> filter -> select_local_indices preserves exact root cluster codes.
        let shuffled = sample.select(&[106, 103, 101, 105, 102]).unwrap();
        let filtered = shuffled.filter(&[true, false, true, true, true]).unwrap();
        // Remaining IDs in local order: [106 (c=2), 101 (c=0), 105 (c=2), 102 (c=0)].
        let kept = filtered.select_local_indices(&[3, 0, 2]).unwrap();
        // Local order now: [102 (c=0), 106 (c=2), 105 (c=2)].
        let iter = kept.cluster_codes().unwrap();
        assert_eq!(iter.len(), 3);
        let kept_codes: Vec<usize> = iter.collect();
        assert_eq!(kept_codes, vec![0, 2, 2]);

        // select_local_indices rejects out-of-bounds and duplicates.
        assert!(matches!(
            filtered.select_local_indices(&[0, 4]),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            filtered.select_local_indices(&[1, 1]),
            Err(SoError::InvalidInput(_))
        ));

        // verify_table_ids succeeds on matching IDs and rejects wrong order, length, or dtype.
        let good_ids = [102_i64, 106, 105];
        let bad_order = [106_i64, 102, 105];
        let vals = [1.0_f64, 2.0, 3.0];
        let tbl_good = TableView::from_columns([
            ("id", ColumnView::I64(&good_ids)),
            ("y", ColumnView::F64(&vals)),
        ])
        .unwrap();
        assert!(kept.verify_table_ids(&tbl_good, "id").is_ok());

        let tbl_bad = TableView::from_columns([
            ("id", ColumnView::I64(&bad_order)),
            ("y", ColumnView::F64(&vals)),
        ])
        .unwrap();
        assert!(matches!(
            kept.verify_table_ids(&tbl_bad, "id"),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            kept.verify_table_ids(&tbl_good, "y"),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            kept.verify_table_ids(&tbl_good, "missing"),
            Err(SoError::InvalidInput(_))
        ));
        let short_ids = [102_i64, 106];
        let tbl_short = TableView::from_columns([("id", ColumnView::I64(&short_ids))]).unwrap();
        assert!(matches!(
            kept.verify_table_ids(&tbl_short, "id"),
            Err(SoError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn validate_regular_time_axis_covers_full_i64_span_and_rejections() {
        // 1. Regular step = 7 on full identity rows and every-other-row filtered selection (step = 14).
        let ids = [10, 20, 30, 40, 50, 60];
        let ts = [1000, 1007, 1014, 1021, 1028, 1035];
        let s = Sample::new(&ids, None)
            .unwrap()
            .with_time_axis(&ts)
            .unwrap();
        assert_eq!(s.rows().validate_regular_time_axis().unwrap(), 7);
        let evens = s
            .rows()
            .filter(&[true, false, true, false, true, false])
            .unwrap();
        assert_eq!(evens.validate_regular_time_axis().unwrap(), 14);

        // 2. Full i64 range `[i64::MIN, i64::MAX]` yields `u64::MAX` via i128 subtraction.
        let s_ext = Sample::new(&[1, 2], None)
            .unwrap()
            .with_time_axis(&[i64::MIN, i64::MAX])
            .unwrap();
        assert_eq!(s_ext.rows().validate_regular_time_axis().unwrap(), u64::MAX);

        // 3. Rejects missing TimeAxis, < 2 rows, scrambled, duplicate, and gapped selections.
        let s_no_ts = Sample::new(&ids, None).unwrap();
        assert!(matches!(
            s_no_ts.rows().validate_regular_time_axis(),
            Err(SoError::InvalidInput(_))
        ));

        let one_row = s.select(&[10]).unwrap();
        assert!(matches!(
            one_row.validate_regular_time_axis(),
            Err(SoError::InsufficientObservations {
                required: 2,
                actual: 1,
                ..
            })
        ));

        let scrambled = s.select(&[10, 30, 20, 40]).unwrap();
        assert!(matches!(
            scrambled.validate_regular_time_axis(),
            Err(SoError::InvalidInput(_))
        ));

        let gapped = s.select(&[10, 20, 40]).unwrap();
        assert!(matches!(
            gapped.validate_regular_time_axis(),
            Err(SoError::InvalidInput(_))
        ));

        let s_dup = Sample::new(&[1, 2, 3], None)
            .unwrap()
            .with_time_axis(&[10, 10, 20])
            .unwrap();
        assert!(matches!(
            s_dup.rows().validate_regular_time_axis(),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn map_unit_ids_to_local_handles_duplicates_subsets_and_unknowns() {
        let sample = Sample::new(&[100, 200, 300, 400], None).unwrap();
        // Full identity rows: arbitrary multiplicity permitted.
        let mapped_full = sample
            .rows()
            .map_unit_ids_to_local(&[300, 100, 300, 400, 100])
            .unwrap();
        assert_eq!(mapped_full, vec![2, 0, 2, 3, 0]);
        assert!(sample.rows().map_unit_ids_to_local(&[]).unwrap().is_empty());
        assert!(matches!(
            sample.rows().map_unit_ids_to_local(&[100, 999]),
            Err(SoError::InvalidInput(_))
        ));

        // Mapped subset rows: preserves local order and rejects root IDs outside selection.
        let sub = sample.select(&[400, 200]).unwrap();
        let mapped_sub = sub.map_unit_ids_to_local(&[200, 400, 200]).unwrap();
        assert_eq!(mapped_sub, vec![1, 0, 1]);
        assert!(matches!(
            sub.map_unit_ids_to_local(&[200, 100]),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn compact_unit_id_and_time_axis_storage_regimes_preserve_exact_semantics() {
        // 1. Contiguous unit IDs across negative, zero, and i64::MIN / i64::MAX boundaries.
        for ids in [
            vec![0_i64, 1, 2, 3, 4],
            vec![i64::MIN, i64::MIN + 1, i64::MIN + 2],
            vec![i64::MAX - 2, i64::MAX - 1, i64::MAX],
        ] {
            let s = Sample::new(&ids, None).unwrap();
            assert!(!s.has_time_axis());
            assert!(s.rows().verify_unit_ids(&ids).is_ok());
            let rev: Vec<i64> = ids.iter().copied().rev().collect();
            let sub = s.select(&rev).unwrap();
            assert!(sub.verify_unit_ids(&rev).is_ok());
            assert_eq!(
                s.rows().map_unit_ids_to_local(&rev).unwrap(),
                (0..ids.len()).rev().collect::<Vec<_>>()
            );
            assert!(matches!(
                s.select(&[ids[0], ids[0]]),
                Err(SoError::InvalidInput(_))
            ));
            let missing = if ids[0] > i64::MIN {
                ids[0] - 1
            } else {
                i64::MAX
            };
            assert!(matches!(
                s.select(&[missing]),
                Err(SoError::InvalidInput(_))
            ));
        }

        // 2. Strictly ascending non-contiguous IDs (Sorted regime, including i64::MIN..i64::MAX).
        let sorted_ids = [i64::MIN, -10, 0, 42, i64::MAX];
        let s_sorted = Sample::new(&sorted_ids, None).unwrap();
        assert!(s_sorted.rows().verify_unit_ids(&sorted_ids).is_ok());
        let picked = s_sorted.select(&[i64::MAX, i64::MIN, 42]).unwrap();
        assert!(picked.verify_unit_ids(&[i64::MAX, i64::MIN, 42]).is_ok());
        assert_eq!(
            s_sorted
                .rows()
                .map_unit_ids_to_local(&[42, i64::MIN])
                .unwrap(),
            vec![3, 0]
        );
        assert!(matches!(
            Sample::new(&[1, 5, 5, 9], None),
            Err(SoError::InvalidInput(_))
        ));

        // 3. Scrambled IDs (Hashed regime) and duplicate detection.
        assert!(matches!(
            Sample::new(&[10, 5, 10], None),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            Sample::new(&[1, 2, 1], None),
            Err(SoError::InvalidInput(_))
        ));

        // 4. Regular ascending TimeAxisIndex materializes lazily and matches exact slice.
        let ids: Vec<i64> = (0..10).collect();
        let ts: Vec<i64> = (0..10).map(|t| 100 + t * 5).collect();
        let s_ts = Sample::new(&ids, None)
            .unwrap()
            .with_time_axis(&ts)
            .unwrap();
        assert!(s_ts.has_time_axis());
        assert_eq!(s_ts.rows().validate_regular_time_axis().unwrap(), 5);
        assert_eq!(s_ts.time_axis().unwrap(), ts.as_slice());

        // Single-unit TimeAxis is non-regular (requires >= 2 periods) and preserves exact slice.
        let s_one = Sample::new(&[7], None)
            .unwrap()
            .with_time_axis(&[42])
            .unwrap();
        assert!(s_one.has_time_axis());
        assert_eq!(s_one.time_axis().unwrap(), &[42]);
        assert!(matches!(
            s_one.rows().validate_regular_time_axis(),
            Err(SoError::InsufficientObservations { .. })
        ));
    }

    #[test]
    fn adr005_rows_raw_retained_active_lineage_and_subgroup_mapping() {
        let ids = [10_i64, 20, 30, 40, 50, 60];
        let clusters = [1_i64, 1, 2, 2, 3, 3];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();
        // Start with a non-identity selection `rows_raw` (reordered subset of root).
        let rows_raw = sample.select(&[60, 20, 40, 10, 50]).unwrap();

        // Step 1: MissingPolicy::Omit drops local indices 1 (id=20) and 3 (id=10).
        let kept_rows = [0usize, 2, 4]; // ids [60, 40, 50]
        let rows_retained = rows_raw.select_local_indices(&kept_rows).unwrap();
        assert_eq!(rows_retained.len(), 3);
        assert_eq!(
            rows_raw.map_subgroup_to_local(&rows_retained).unwrap(),
            vec![0, 2, 4]
        );

        // Step 2: Zero-weight row at retained index 1 (id=40) excluded from active set.
        let active_rel = [0usize, 2]; // ids [60, 50]
        let rows_active = rows_retained.select_local_indices(&active_rel).unwrap();
        assert_eq!(rows_active.len(), 2);
        assert_eq!(
            rows_retained.map_subgroup_to_local(&rows_active).unwrap(),
            vec![0, 2]
        );
        assert_eq!(
            rows_raw.map_subgroup_to_local(&rows_active).unwrap(),
            vec![0, 4]
        );

        // same_selection verifies cross-stage alignment and rejects reordered/other-root handles.
        let rows_retained_dup = sample.select(&[60, 40, 50]).unwrap();
        assert!(rows_retained.same_selection(&rows_retained_dup));
        let rows_retained_reordered = sample.select(&[40, 60, 50]).unwrap();
        assert!(!rows_retained.same_selection(&rows_retained_reordered));

        let other_sample = Sample::new(&ids, Some(&clusters)).unwrap();
        let other_rows = other_sample.select(&[60, 40, 50]).unwrap();
        assert!(!rows_retained.same_selection(&other_rows));
        assert!(matches!(
            rows_raw.map_subgroup_to_local(&other_rows),
            Err(SoError::InvalidInput(_))
        ));

        // Unit outside `rows_raw` (id=30) fails map_subgroup_to_local loudly.
        let outside = sample.select(&[60, 30]).unwrap();
        assert!(matches!(
            rows_raw.map_subgroup_to_local(&outside),
            Err(SoError::InvalidInput(_))
        ));
    }
}
