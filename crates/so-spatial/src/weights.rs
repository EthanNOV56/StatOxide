//! Compressed Sparse Row (CSR) spatial weights, adjacency/distance constructors,
//! standardization modes, exact $S_0 / S_1 / S_2$ invariants, and Kolmogorov BFS
//! Ord-similarity detection.

use std::collections::{HashMap, VecDeque};

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::{Mat, MatRef, SparseCsc, validate_finite_mat};

/// Grid and polygon contiguity criterion matching `spdep::poly2nb` and `libpysal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Contiguity {
    /// Shared boundary edge of positive length (`spdep` `queen = FALSE`).
    Rook,
    /// Shared vertex or boundary point within snap tolerance (`spdep` `queen = TRUE`).
    #[default]
    Queen,
}

/// Symmetrization rule for $k$-nearest-neighbor spatial weight graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnnSymmetry {
    /// Directed $k$-NN graph ($j \in \text{kNN}(i)$).
    #[default]
    None,
    /// Symmetric mutual $k$-NN ($j \in \text{kNN}(i) \land i \in \text{kNN}(j)$).
    Mutual,
    /// Symmetric union $k$-NN ($j \in \text{kNN}(i) \lor i \in \text{kNN}(j)$).
    Union,
}

/// Spatial weight standardization style matching `spdep::nb2listw` and `libpysal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightStyle {
    /// Unstandardized weights (`"B"`): $w_{ij} = w_{ij}^{(0)}$.
    Binary,
    /// Row-standardized weights (`"W"`): $w_{ij} = w_{ij}^{(0)} / \sum_k w_{ik}^{(0)}$.
    #[default]
    Row,
    /// Globally standardized weights (`"C"`): $w_{ij} = (n_{\text{eff}} / \sum_{k,l} w_{kl}^{(0)}) w_{ij}^{(0)}$.
    Global,
    /// Tiefelsdorf–Griffith–Boots (1999) variance-stabilizing (`"S"` / `"V"`):
    /// unit row $L_2$-norm intermediate weights rescaled to total sum $n_{\text{eff}}$.
    VarianceStabilizing,
}

/// Policy governing observations with zero neighbors (islands, $w_{i\cdot} = 0$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IslandPolicy {
    /// Reject spatial weight matrices containing any island (`spdep` `zero.policy = FALSE`).
    #[default]
    Error,
    /// Permit zero rows and track effective non-island count $n_{\text{eff}}$ (`zero.policy = TRUE`).
    AllowZero,
}

/// Constructive Ord (1975) similarity witness $W = D^{-1} W_0$ with $\tilde{W} = D^{1/2} W D^{-1/2}$
/// strictly symmetric and stored in lower-triangle-only CSC (`row >= col`) plus full symmetric CSR.
#[derive(Debug, Clone)]
pub(crate) struct OrdSymSimilarity {
    pub(crate) d_sqrt: Vec<f64>,
    pub(crate) d_inv_sqrt: Vec<f64>,
    /// Strictly lower-triangle (`row >= col`) CSC of $\tilde{W}$, required by
    /// `so_linalg::sparse_spd_trace_ainv_b_with_workspace`.
    pub(crate) w_tilde_lower_csc: SparseCsc,
    pub(crate) w_tilde_row_ptr: Vec<usize>,
    pub(crate) w_tilde_col_idx: Vec<usize>,
    pub(crate) w_tilde_values: Vec<f64>,
}

/// Compressed Sparse Row (CSR) spatial weights matrix $W \in \mathbb{R}^{n \times n}$
/// with precomputed transpose $W^\top$, exact $S_0 / S_1 / S_2$ invariants, island tracking,
/// and constructive Ord-similarity detection.
#[derive(Debug, Clone)]
pub struct SpatialWeights {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    t_row_ptr: Vec<usize>,
    t_col_idx: Vec<usize>,
    t_values: Vec<f64>,
    row_sums: Vec<f64>,
    col_sums: Vec<f64>,
    s0: f64,
    s1: f64,
    s2: f64,
    trace_w: f64,
    trace_w2: f64,
    trace_wtw: f64,
    has_zero_diag: bool,
    is_symmetric: bool,
    islands: Vec<usize>,
    n_eff: usize,
    style: WeightStyle,
    island_policy: IslandPolicy,
    ord_sim: Option<OrdSymSimilarity>,
}

#[derive(Serialize, Deserialize)]
struct SpatialWeightsPayload {
    n: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    style: WeightStyle,
    island_policy: IslandPolicy,
}

impl Serialize for SpatialWeights {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let payload = SpatialWeightsPayload {
            n: self.n,
            row_ptr: self.row_ptr.clone(),
            col_idx: self.col_idx.clone(),
            values: self.values.clone(),
            style: self.style,
            island_policy: self.island_policy,
        };
        payload.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SpatialWeights {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let payload = SpatialWeightsPayload::deserialize(deserializer)?;
        Self::from_validated_csr(
            payload.n,
            payload.row_ptr,
            payload.col_idx,
            payload.values,
            payload.style,
            payload.island_policy,
            None,
        )
        .map_err(serde::de::Error::custom)
    }
}

impl PartialEq for SpatialWeights {
    fn eq(&self, other: &Self) -> bool {
        self.n == other.n
            && self.row_ptr == other.row_ptr
            && self.col_idx == other.col_idx
            && self.values == other.values
            && self.style == other.style
            && self.island_policy == other.island_policy
    }
}

impl SpatialWeights {
    /// Build a regular `nrows x ncols` lattice spatial weights matrix with linear index
    /// `i = r * ncols + c`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `nrows == 0`, `ncols == 0`, or `nrows * ncols < 2`.
    pub fn from_grid(
        nrows: usize,
        ncols: usize,
        contiguity: Contiguity,
        style: WeightStyle,
    ) -> SoResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(SoError::InvalidInput(format!(
                "SpatialWeights::from_grid requires positive grid dimensions, got {nrows}x{ncols}"
            )));
        }
        let n = nrows.checked_mul(ncols).ok_or_else(|| {
            SoError::InvalidInput("SpatialWeights::from_grid: grid size overflow".to_owned())
        })?;
        if n < 2 {
            return Err(SoError::InvalidInput(
                "SpatialWeights::from_grid requires at least 2 cells (no non-island graph for 1x1)"
                    .to_owned(),
            ));
        }

        let max_deg = match contiguity {
            Contiguity::Rook => 4,
            Contiguity::Queen => 8,
        };
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::with_capacity(n * max_deg);
        let mut values = Vec::with_capacity(n * max_deg);
        row_ptr.push(0);

        for r in 0..nrows {
            let r_lo = r.saturating_sub(1);
            let r_hi = (r + 1).min(nrows - 1);
            for c in 0..ncols {
                let c_lo = c.saturating_sub(1);
                let c_hi = (c + 1).min(ncols - 1);
                for nr in r_lo..=r_hi {
                    for nc in c_lo..=c_hi {
                        if nr == r && nc == c {
                            continue;
                        }
                        if matches!(contiguity, Contiguity::Rook)
                            && (nr.abs_diff(r) + nc.abs_diff(c) != 1)
                        {
                            continue;
                        }
                        col_idx.push(nr * ncols + nc);
                        values.push(1.0);
                    }
                }
                row_ptr.push(col_idx.len());
            }
        }

        Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, IslandPolicy::Error)
    }

    /// Build polygon contiguity weights from closed or open 2D exterior rings.
    ///
    /// - [`Contiguity::Queen`]: polygons sharing at least one vertex or boundary contact
    ///   within `snap_tol`.
    /// - [`Contiguity::Rook`]: polygons sharing a collinear boundary edge overlap of length
    ///   strictly greater than `snap_tol` (corner-only touches excluded).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] for invalid rings,
    /// negative/non-finite `snap_tol`, or disallowed islands.
    pub fn from_polygons(
        rings: &[Vec<[f64; 2]>],
        contiguity: Contiguity,
        snap_tol: f64,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        let n = rings.len();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SpatialWeights::from_polygons".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if !snap_tol.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "snap_tol".to_owned(),
                index: 0,
            });
        }
        if snap_tol < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "snap_tol must be non-negative, got {snap_tol}"
            )));
        }

        let mut polys: Vec<PolygonGeom> = Vec::with_capacity(n);
        for (idx, ring) in rings.iter().enumerate() {
            if ring.len() < 3 {
                return Err(SoError::InvalidInput(format!(
                    "polygon {idx} must have at least 3 vertices, got {}",
                    ring.len()
                )));
            }
            for (v_idx, pt) in ring.iter().enumerate() {
                if !pt[0].is_finite() || !pt[1].is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: format!("rings[{idx}]"),
                        index: v_idx,
                    });
                }
            }
            polys.push(PolygonGeom::from_ring(ring, snap_tol));
        }

        // Sweep-and-prune over sorted AABB min_x.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| polys[a].min_x.total_cmp(&polys[b].min_x));

        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for pos_a in 0..n {
            let i = order[pos_a];
            let pi = &polys[i];
            for &j in &order[(pos_a + 1)..n] {
                let pj = &polys[j];
                if pj.min_x > pi.max_x {
                    break;
                }
                if pi.max_y >= pj.min_y && pj.max_y >= pi.min_y {
                    let pair = if i < j { (i, j) } else { (j, i) };
                    candidates.push(pair);
                }
            }
        }

        let edges: Vec<(usize, usize)> = candidates
            .into_par_iter()
            .filter(|&(i, j)| polygons_contiguous(&polys[i], &polys[j], contiguity, snap_tol))
            .collect();

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, j) in edges {
            adj[i].push(j);
            adj[j].push(i);
        }
        let (row_ptr, col_idx, values) = adjacency_to_binary_csr(n, &mut adj);
        Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, island_policy)
    }

    /// Build exact $k$-nearest-neighbor spatial weights over Euclidean coordinates using a
    /// static median-split KD-tree with deterministic lowest-index tie breaking.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InsufficientObservations`] on invalid coordinates, `k == 0`, `k >= n`, or
    /// disallowed islands (possible under [`KnnSymmetry::Mutual`]).
    pub fn from_knn(
        coords: MatRef<'_, f64>,
        k: usize,
        symmetry: KnnSymmetry,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        validate_finite_mat("coords", coords)?;
        let n = coords.nrows();
        let d = coords.ncols();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SpatialWeights::from_knn".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if d == 0 {
            return Err(SoError::InvalidInput(
                "SpatialWeights::from_knn requires at least 1 coordinate dimension".to_owned(),
            ));
        }
        if k == 0 || k >= n {
            return Err(SoError::InvalidInput(format!(
                "SpatialWeights::from_knn requires 1 <= k < n ({n}), got k={k}"
            )));
        }

        let flat_coords = extract_flat_coords(coords);
        let kdtree = KdTree::build(&flat_coords, n, d);

        let directed: Vec<Vec<usize>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let query = &flat_coords[i * d..(i + 1) * d];
                kdtree.knn_excluding(query, i, k)
            })
            .collect();

        match symmetry {
            KnnSymmetry::None => {
                let mut adj = directed;
                let (row_ptr, col_idx, values) = adjacency_to_binary_csr(n, &mut adj);
                Self::from_csr(n, row_ptr, col_idx, values, style, island_policy)
            }
            KnnSymmetry::Union => {
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
                for (i, nbrs) in directed.iter().enumerate() {
                    for &j in nbrs {
                        adj[i].push(j);
                        adj[j].push(i);
                    }
                }
                let (row_ptr, col_idx, values) = adjacency_to_binary_csr(n, &mut adj);
                Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, island_policy)
            }
            KnnSymmetry::Mutual => {
                let mut sorted_dir = directed;
                for nbrs in &mut sorted_dir {
                    nbrs.sort_unstable();
                }
                let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
                for (i, nbrs) in sorted_dir.iter().enumerate() {
                    for &j in nbrs {
                        if sorted_dir[j].binary_search(&i).is_ok() {
                            adj[i].push(j);
                        }
                    }
                }
                let (row_ptr, col_idx, values) = adjacency_to_binary_csr(n, &mut adj);
                Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, island_policy)
            }
        }
    }

    /// Build symmetric distance-band binary weights connecting pairs $i \ne j$ with
    /// $d_{\min} < d_{ij} \le d_{\max}$ (or $0 \le d_{ij} \le d_{\max}$ when `d_min == 0.0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if coordinates or
    /// distance thresholds are invalid, or if islands occur under [`IslandPolicy::Error`].
    pub fn from_distance_band(
        coords: MatRef<'_, f64>,
        d_min: f64,
        d_max: f64,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        validate_finite_mat("coords", coords)?;
        let n = coords.nrows();
        let d = coords.ncols();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SpatialWeights::from_distance_band".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if d == 0 {
            return Err(SoError::InvalidInput(
                "SpatialWeights::from_distance_band requires at least 1 coordinate dimension"
                    .to_owned(),
            ));
        }
        if !d_min.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "d_min".to_owned(),
                index: 0,
            });
        }
        validate_positive("d_max", d_max)?;
        if d_min < 0.0 || d_min >= d_max {
            return Err(SoError::InvalidInput(format!(
                "SpatialWeights::from_distance_band requires 0 <= d_min < d_max, got [{d_min}, {d_max}]"
            )));
        }

        let flat_coords = extract_flat_coords(coords);
        let d_min_sq = d_min * d_min;
        let d_max_sq = d_max * d_max;
        let include_zero = d_min == 0.0;

        let mut adj: Vec<Vec<usize>> = if d <= 3 {
            radius_neighbors_grid(&flat_coords, n, d, d_max, |dist_sq| {
                dist_sq <= d_max_sq && (include_zero || dist_sq > d_min_sq)
            })
        } else {
            let kdtree = KdTree::build(&flat_coords, n, d);
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let q = &flat_coords[i * d..(i + 1) * d];
                    kdtree
                        .radius_excluding(q, i, d_max_sq)
                        .into_iter()
                        .filter_map(|(j, dist_sq)| {
                            if include_zero || dist_sq > d_min_sq {
                                Some(j)
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect()
        };

        let (row_ptr, col_idx, values) = adjacency_to_binary_csr(n, &mut adj);
        Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, island_policy)
    }

    /// Build symmetric inverse-distance weights $w_{ij}^{(0)} = d_{ij}^{-\alpha}$ ($\alpha > 0$)
    /// optionally truncated at `cutoff`.
    ///
    /// Co-located points ($d_{ij} = 0$ for $i \ne j$) are rejected with [`SoError::InvalidInput`]
    /// unless a strictly positive `min_dist_floor` is provided.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::NonFiniteInput`], or
    /// [`SoError::InsufficientObservations`] for invalid inputs, co-located points without floor,
    /// or disallowed islands.
    pub fn from_idw(
        coords: MatRef<'_, f64>,
        alpha: f64,
        cutoff: Option<f64>,
        min_dist_floor: Option<f64>,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        validate_finite_mat("coords", coords)?;
        validate_positive("alpha", alpha)?;
        let n = coords.nrows();
        let d = coords.ncols();
        if n < 2 {
            return Err(SoError::InsufficientObservations {
                context: "SpatialWeights::from_idw".to_owned(),
                required: 2,
                actual: n,
            });
        }
        if d == 0 {
            return Err(SoError::InvalidInput(
                "SpatialWeights::from_idw requires at least 1 coordinate dimension".to_owned(),
            ));
        }
        if let Some(c) = cutoff {
            validate_positive("cutoff", c)?;
        }
        let floor = match min_dist_floor {
            Some(f) => {
                if !f.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "min_dist_floor".to_owned(),
                        index: 0,
                    });
                }
                if f < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "min_dist_floor must be non-negative, got {f}"
                    )));
                }
                f
            }
            None => 0.0,
        };

        let flat_coords = extract_flat_coords(coords);
        let rows: Vec<SoResult<Vec<(usize, f64)>>> = match cutoff {
            Some(c) => {
                let c_sq = c * c;
                if d <= 3 {
                    let nbr_lists =
                        radius_neighbors_grid(&flat_coords, n, d, c, |dist_sq| dist_sq <= c_sq);
                    nbr_lists
                        .into_par_iter()
                        .enumerate()
                        .map(|(i, mut nbrs)| {
                            nbrs.sort_unstable();
                            let qi = &flat_coords[i * d..(i + 1) * d];
                            let mut row = Vec::with_capacity(nbrs.len());
                            for j in nbrs {
                                let qj = &flat_coords[j * d..(j + 1) * d];
                                let dist = sq_dist_slice(qi, qj).sqrt();
                                let w_val = idw_weight(dist, alpha, floor, i, j)?;
                                row.push((j, w_val));
                            }
                            Ok(row)
                        })
                        .collect()
                } else {
                    let kdtree = KdTree::build(&flat_coords, n, d);
                    (0..n)
                        .into_par_iter()
                        .map(|i| {
                            let qi = &flat_coords[i * d..(i + 1) * d];
                            let mut hits = kdtree.radius_excluding(qi, i, c_sq);
                            hits.sort_unstable_by_key(|&(j, _)| j);
                            let mut row = Vec::with_capacity(hits.len());
                            for (j, dist_sq) in hits {
                                let w_val = idw_weight(dist_sq.sqrt(), alpha, floor, i, j)?;
                                row.push((j, w_val));
                            }
                            Ok(row)
                        })
                        .collect()
                }
            }
            None => (0..n)
                .into_par_iter()
                .map(|i| {
                    let qi = &flat_coords[i * d..(i + 1) * d];
                    let mut row = Vec::with_capacity(n - 1);
                    for j in 0..n {
                        if j == i {
                            continue;
                        }
                        let qj = &flat_coords[j * d..(j + 1) * d];
                        let dist = sq_dist_slice(qi, qj).sqrt();
                        let w_val = idw_weight(dist, alpha, floor, i, j)?;
                        row.push((j, w_val));
                    }
                    Ok(row)
                })
                .collect(),
        };

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        for row_res in rows {
            let row = row_res?;
            for (j, v) in row {
                col_idx.push(j);
                values.push(v);
            }
            row_ptr.push(col_idx.len());
        }

        Self::standardize_symmetric_raw(n, row_ptr, col_idx, values, style, island_policy)
    }

    /// Construct a validated [`SpatialWeights`] matrix directly from CSR arrays
    /// `(n, row_ptr, col_idx, values)` with strictly increasing column indices per row.
    ///
    /// When `style` is [`WeightStyle::Binary`], the supplied `values` are kept verbatim;
    /// otherwise the requested standardization is applied.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], or
    /// [`SoError::NonFiniteInput`] if the CSR buffers are malformed or islands violate `island_policy`.
    pub fn from_csr(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        validate_csr_structure(n, &row_ptr, &col_idx, &values)?;
        let (std_vals, prov_d) =
            standardize_csr_values(n, &row_ptr, &col_idx, &values, style, island_policy, false)?;
        Self::from_validated_csr(n, row_ptr, col_idx, std_vals, style, island_policy, prov_d)
    }

    /// Return a re-standardized copy of this weight matrix under `style` and `island_policy`.
    ///
    /// For [`WeightStyle::Binary`], all nonzero weights are reset to `1.0` (matching R `spdep`
    /// `"B"` and `libpysal` `"b"`), whereas [`Self::from_csr`] with `WeightStyle::Binary`
    /// preserves caller-supplied custom weights verbatim.
    ///
    /// # Errors
    ///
    /// Propagates validation or island errors.
    pub fn standardize(&self, style: WeightStyle, island_policy: IslandPolicy) -> SoResult<Self> {
        let values = match style {
            WeightStyle::Binary => self
                .values
                .iter()
                .map(|&v| if v != 0.0 { 1.0 } else { 0.0 })
                .collect(),
            _ => self.values.clone(),
        };
        Self::from_csr(
            self.n,
            self.row_ptr.clone(),
            self.col_idx.clone(),
            values,
            style,
            island_policy,
        )
    }

    /// Return a copy of this weight matrix with diagonal self-weights `self_weight` inserted
    /// (or replaced) and standardized according to `style`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] if `self_weight` is
    /// invalid.
    pub fn with_self_weights(&self, self_weight: f64, style: WeightStyle) -> SoResult<Self> {
        if !self_weight.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "self_weight".to_owned(),
                index: 0,
            });
        }
        let mut new_row_ptr = Vec::with_capacity(self.n + 1);
        let mut new_col_idx = Vec::with_capacity(self.values.len() + self.n);
        let mut new_values = Vec::with_capacity(self.values.len() + self.n);
        new_row_ptr.push(0);

        for i in 0..self.n {
            let (cols, vals) = self.row_entries(i);
            let mut inserted = false;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if !inserted && c > i {
                    new_col_idx.push(i);
                    new_values.push(self_weight);
                    inserted = true;
                }
                if c == i {
                    new_col_idx.push(i);
                    new_values.push(self_weight);
                    inserted = true;
                } else {
                    new_col_idx.push(c);
                    new_values.push(v);
                }
            }
            if !inserted {
                new_col_idx.push(i);
                new_values.push(self_weight);
            }
            new_row_ptr.push(new_col_idx.len());
        }

        Self::from_csr(
            self.n,
            new_row_ptr,
            new_col_idx,
            new_values,
            style,
            self.island_policy,
        )
    }

    fn standardize_symmetric_raw(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        raw_values: Vec<f64>,
        style: WeightStyle,
        island_policy: IslandPolicy,
    ) -> SoResult<Self> {
        validate_csr_structure(n, &row_ptr, &col_idx, &raw_values)?;
        let (std_vals, prov_d) = standardize_csr_values(
            n,
            &row_ptr,
            &col_idx,
            &raw_values,
            style,
            island_policy,
            true,
        )?;
        Self::from_validated_csr(n, row_ptr, col_idx, std_vals, style, island_policy, prov_d)
    }

    fn from_validated_csr(
        n: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<usize>,
        values: Vec<f64>,
        style: WeightStyle,
        island_policy: IslandPolicy,
        provenance_d: Option<Vec<f64>>,
    ) -> SoResult<Self> {
        validate_csr_structure(n, &row_ptr, &col_idx, &values)?;

        // Compute row sums, col sums, diagonal flags, islands.
        let mut row_sums = vec![0.0_f64; n];
        let mut col_sums = vec![0.0_f64; n];
        let mut trace_w = 0.0_f64;
        let mut trace_wtw = 0.0_f64;
        let mut has_zero_diag = true;

        for i in 0..n {
            let mut rsum = 0.0_f64;
            for idx in row_ptr[i]..row_ptr[i + 1] {
                let j = col_idx[idx];
                let v = values[idx];
                rsum += v;
                col_sums[j] += v;
                trace_wtw += v * v;
                if j == i && v != 0.0 {
                    trace_w += v;
                    has_zero_diag = false;
                }
            }
            row_sums[i] = rsum;
        }

        let islands: Vec<usize> = (0..n)
            .filter(|&i| row_ptr[i] == row_ptr[i + 1] || row_sums[i] == 0.0)
            .collect();
        if matches!(island_policy, IslandPolicy::Error) && !islands.is_empty() {
            let preview: Vec<String> = islands.iter().take(10).map(usize::to_string).collect();
            let suffix = if islands.len() > 10 { ", ..." } else { "" };
            return Err(SoError::InvalidInput(format!(
                "SpatialWeights contains {} island(s) under IslandPolicy::Error: [{}{suffix}]",
                islands.len(),
                preview.join(", ")
            )));
        }
        let n_eff = n - islands.len();

        // Build transposed CSR W^T.
        let (t_row_ptr, t_col_idx, t_values) = transpose_csr(n, &row_ptr, &col_idx, &values);

        // Compute exact S0, S1, S2, trace(W^2), and symmetry check in O(nnz).
        let s0: f64 = row_sums.iter().sum();
        let s2: f64 = row_sums
            .iter()
            .zip(col_sums.iter())
            .map(|(&r, &c)| (r + c) * (r + c))
            .sum();

        let mut trace_w2 = 0.0_f64;
        let mut max_asym = 0.0_f64;
        let mut max_entry = 0.0_f64;
        for i in 0..n {
            let cols_w = &col_idx[row_ptr[i]..row_ptr[i + 1]];
            let vals_w = &values[row_ptr[i]..row_ptr[i + 1]];
            let cols_t = &t_col_idx[t_row_ptr[i]..t_row_ptr[i + 1]];
            let vals_t = &t_values[t_row_ptr[i]..t_row_ptr[i + 1]];

            let mut a = 0usize;
            let mut b = 0usize;
            while a < cols_w.len() && b < cols_t.len() {
                match cols_w[a].cmp(&cols_t[b]) {
                    std::cmp::Ordering::Equal => {
                        let wij = vals_w[a];
                        let wji = vals_t[b];
                        trace_w2 += wij * wji;
                        max_asym = max_asym.max((wij - wji).abs());
                        max_entry = max_entry.max(wij.abs()).max(wji.abs());
                        a += 1;
                        b += 1;
                    }
                    std::cmp::Ordering::Less => {
                        let wij = vals_w[a];
                        max_asym = max_asym.max(wij.abs());
                        max_entry = max_entry.max(wij.abs());
                        a += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        let wji = vals_t[b];
                        max_asym = max_asym.max(wji.abs());
                        max_entry = max_entry.max(wji.abs());
                        b += 1;
                    }
                }
            }
            while a < cols_w.len() {
                let wij = vals_w[a];
                max_asym = max_asym.max(wij.abs());
                max_entry = max_entry.max(wij.abs());
                a += 1;
            }
            while b < cols_t.len() {
                let wji = vals_t[b];
                max_asym = max_asym.max(wji.abs());
                max_entry = max_entry.max(wji.abs());
                b += 1;
            }
        }
        // Exact algebraic identity: S1 = 0.5 * sum_{i,j} (w_ij + w_ji)^2 = tr(W^2 + W^T W).
        let s1 = trace_w2 + trace_wtw;
        let is_symmetric = max_asym <= 1e-12 * max_entry.max(1.0);

        // Constructive Ord similarity detection (provenance fast path or Kolmogorov BFS).
        let w_csr = CsrRef {
            row_ptr: &row_ptr,
            col_idx: &col_idx,
            values: &values,
        };
        let wt_csr = CsrRef {
            row_ptr: &t_row_ptr,
            col_idx: &t_col_idx,
            values: &t_values,
        };
        let ord_sim = if let Some(d_vec) = provenance_d {
            build_ord_similarity_from_d(n, w_csr, wt_csr, &d_vec)?
        } else if is_symmetric {
            let d_ones = vec![1.0_f64; n];
            build_ord_similarity_from_d(n, w_csr, wt_csr, &d_ones)?
        } else {
            detect_ord_similarity_bfs(n, w_csr, wt_csr)?
        };

        Ok(Self {
            n,
            row_ptr,
            col_idx,
            values,
            t_row_ptr,
            t_col_idx,
            t_values,
            row_sums,
            col_sums,
            s0,
            s1,
            s2,
            trace_w,
            trace_w2,
            trace_wtw,
            has_zero_diag,
            is_symmetric,
            islands,
            n_eff,
            style,
            island_policy,
            ord_sim,
        })
    }

    /// Number of spatial units $n$.
    #[inline]
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of stored non-zero spatial weights.
    #[inline]
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of non-island observations $n_{\text{eff}} = n - |\mathcal{I}_0|$.
    #[inline]
    #[must_use]
    pub fn n_eff(&self) -> usize {
        self.n_eff
    }

    /// CSR row pointer slice (length $n + 1$).
    #[inline]
    #[must_use]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    /// CSR column index slice (length `nnz()`).
    #[inline]
    #[must_use]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// CSR weight value slice (length `nnz()`).
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Row sums $w_{i\cdot} = \sum_j w_{ij}$.
    #[inline]
    #[must_use]
    pub fn row_sums(&self) -> &[f64] {
        &self.row_sums
    }

    /// Column sums $w_{\cdot i} = \sum_j w_{ji}$.
    #[inline]
    #[must_use]
    pub fn col_sums(&self) -> &[f64] {
        &self.col_sums
    }

    /// Total weight sum $S_0 = \sum_{i,j} w_{ij}$.
    #[inline]
    #[must_use]
    pub fn s0(&self) -> f64 {
        self.s0
    }

    /// Cliff–Ord invariant $S_1 = \frac{1}{2}\sum_{i,j}(w_{ij} + w_{ji})^2 = \operatorname{tr}(W^2 + W^\top W)$.
    #[inline]
    #[must_use]
    pub fn s1(&self) -> f64 {
        self.s1
    }

    /// Cliff–Ord invariant $S_2 = \sum_i (w_{i\cdot} + w_{\cdot i})^2$.
    #[inline]
    #[must_use]
    pub fn s2(&self) -> f64 {
        self.s2
    }

    /// Indices of island observations ($w_{i\cdot} = 0$).
    #[inline]
    #[must_use]
    pub fn islands(&self) -> &[usize] {
        &self.islands
    }

    /// Returns `true` if any observation has zero neighbors.
    #[inline]
    #[must_use]
    pub fn has_islands(&self) -> bool {
        !self.islands.is_empty()
    }

    /// Returns `true` if $W = W^\top$ within numerical tolerance.
    #[inline]
    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric
    }

    /// Returns `true` if $W$ is Ord-similar to a real symmetric matrix $\tilde{W} = D^{1/2} W D^{-1/2}$.
    #[inline]
    #[must_use]
    pub fn is_symmetric_similar(&self) -> bool {
        self.ord_sim.is_some()
    }

    /// Active standardization style.
    #[inline]
    #[must_use]
    pub fn style(&self) -> WeightStyle {
        self.style
    }

    /// Active island handling policy.
    #[inline]
    #[must_use]
    pub fn island_policy(&self) -> IslandPolicy {
        self.island_policy
    }

    /// Returns `true` if all diagonal entries $w_{ii}$ are zero.
    #[inline]
    #[must_use]
    pub fn has_zero_diag(&self) -> bool {
        self.has_zero_diag
    }

    /// Compute the spatial lag $W x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x` is invalid.
    pub fn lag(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        let mut out = vec![0.0_f64; self.n];
        self.lag_into(x, &mut out)?;
        Ok(out)
    }

    /// Compute the spatial lag $W x$ into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid slices.
    pub fn lag_into(&self, x: &[f64], out: &mut [f64]) -> SoResult<()> {
        if x.len() != self.n {
            return Err(SoError::DimensionMismatch {
                context: "SpatialWeights::lag input".to_owned(),
                expected: self.n,
                actual: x.len(),
            });
        }
        if out.len() != self.n {
            return Err(SoError::DimensionMismatch {
                context: "SpatialWeights::lag output".to_owned(),
                expected: self.n,
                actual: out.len(),
            });
        }
        validate_finite_slice("x", x)?;
        self.lag_unchecked_into(x, out);
        Ok(())
    }

    /// Compute the transposed spatial lag $W^\top x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x` is invalid.
    pub fn lag_transpose(&self, x: &[f64]) -> SoResult<Vec<f64>> {
        if x.len() != self.n {
            return Err(SoError::DimensionMismatch {
                context: "SpatialWeights::lag_transpose input".to_owned(),
                expected: self.n,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let mut out = vec![0.0_f64; self.n];
        self.lag_transpose_unchecked_into(x, &mut out);
        Ok(out)
    }

    /// Compute the matrix spatial lag $W X$ for $X \in \mathbb{R}^{n \times p}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x` is invalid.
    pub fn lag_mat(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        validate_finite_mat("x", x)?;
        if x.nrows() != self.n {
            return Err(SoError::DimensionMismatch {
                context: "SpatialWeights::lag_mat rows".to_owned(),
                expected: self.n,
                actual: x.nrows(),
            });
        }
        let p = x.ncols();
        let mut out = Mat::<f64>::zeros(self.n, p);
        let mut col_buf = vec![0.0_f64; self.n];
        let mut lag_buf = vec![0.0_f64; self.n];
        for j in 0..p {
            for i in 0..self.n {
                col_buf[i] = x[(i, j)];
            }
            self.lag_unchecked_into(&col_buf, &mut lag_buf);
            for i in 0..self.n {
                out[(i, j)] = lag_buf[i];
            }
        }
        Ok(out)
    }

    /// Materialize a dense $n \times n$ matrix copy of $W$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if $n^2$ overflows `usize`.
    pub fn to_dense(&self) -> SoResult<Mat<f64>> {
        if self.n.checked_mul(self.n).is_none() {
            return Err(SoError::InvalidInput(
                "SpatialWeights::to_dense: dense matrix size overflows usize".to_owned(),
            ));
        }
        let mut mat = Mat::<f64>::zeros(self.n, self.n);
        for i in 0..self.n {
            for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                mat[(i, self.col_idx[idx])] = self.values[idx];
            }
        }
        Ok(mat)
    }

    #[inline]
    pub(crate) fn row_entries(&self, i: usize) -> (&[usize], &[f64]) {
        let s = self.row_ptr[i];
        let e = self.row_ptr[i + 1];
        (&self.col_idx[s..e], &self.values[s..e])
    }

    #[inline]
    pub(crate) fn t_row_entries(&self, i: usize) -> (&[usize], &[f64]) {
        let s = self.t_row_ptr[i];
        let e = self.t_row_ptr[i + 1];
        (&self.t_col_idx[s..e], &self.t_values[s..e])
    }

    #[inline]
    pub(crate) fn ord_similarity(&self) -> Option<&OrdSymSimilarity> {
        self.ord_sim.as_ref()
    }

    #[inline]
    pub(crate) fn trace_w2(&self) -> f64 {
        self.trace_w2
    }

    #[inline]
    pub(crate) fn trace_wtw(&self) -> f64 {
        self.trace_wtw
    }

    pub(crate) fn lag_unchecked_into(&self, x: &[f64], out: &mut [f64]) {
        if self.n >= 4096 {
            let row_ptr = &self.row_ptr;
            let col_idx = &self.col_idx;
            let values = &self.values;
            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                let mut acc = 0.0_f64;
                for idx in row_ptr[i]..row_ptr[i + 1] {
                    acc += values[idx] * x[col_idx[idx]];
                }
                *slot = acc;
            });
        } else {
            for (i, slot) in out.iter_mut().enumerate().take(self.n) {
                let mut acc = 0.0_f64;
                for idx in self.row_ptr[i]..self.row_ptr[i + 1] {
                    acc += self.values[idx] * x[self.col_idx[idx]];
                }
                *slot = acc;
            }
        }
    }

    pub(crate) fn lag_transpose_unchecked_into(&self, x: &[f64], out: &mut [f64]) {
        if self.n >= 4096 {
            let row_ptr = &self.t_row_ptr;
            let col_idx = &self.t_col_idx;
            let values = &self.t_values;
            out.par_iter_mut().enumerate().for_each(|(i, slot)| {
                let mut acc = 0.0_f64;
                for idx in row_ptr[i]..row_ptr[i + 1] {
                    acc += values[idx] * x[col_idx[idx]];
                }
                *slot = acc;
            });
        } else {
            for (i, slot) in out.iter_mut().enumerate().take(self.n) {
                let mut acc = 0.0_f64;
                for idx in self.t_row_ptr[i]..self.t_row_ptr[i + 1] {
                    acc += self.t_values[idx] * x[self.t_col_idx[idx]];
                }
                *slot = acc;
            }
        }
    }

    /// Compute exact traces $(\mu_0, \mu_1, \mu_2, \mu_3, \mu_4) = (\operatorname{tr}(W^0), \dots, \operatorname{tr}(W^4))$
    /// in $O(\sum_i d_i^2)$ without materializing $W^2$.
    pub(crate) fn exact_power_traces_4(&self) -> [f64; 5] {
        let n = self.n;
        let mu0 = n as f64;
        let mu1 = self.trace_w;
        let mu2 = self.trace_w2;

        struct TraceAcc {
            vals_r: Vec<f64>,
            marks_r: Vec<u32>,
            touched_r: Vec<usize>,
            vals_c: Vec<f64>,
            marks_c: Vec<u32>,
            touched_c: Vec<usize>,
            epoch: u32,
        }

        let init_acc = || TraceAcc {
            vals_r: vec![0.0_f64; n],
            marks_r: vec![0_u32; n],
            touched_r: Vec::new(),
            vals_c: vec![0.0_f64; n],
            marks_c: vec![0_u32; n],
            touched_c: Vec::new(),
            epoch: 0,
        };

        let (mu3, mu4) = (0..n)
            .into_par_iter()
            .map_init(init_acc, |acc, i| {
                acc.epoch = acc.epoch.wrapping_add(1);
                if acc.epoch == 0 {
                    acc.marks_r.fill(0);
                    acc.marks_c.fill(0);
                    acc.epoch = 1;
                }
                let ep = acc.epoch;
                acc.touched_r.clear();
                acc.touched_c.clear();

                // Row i of W^2: r_i(k) = sum_j W_{ij} W_{jk}
                let (cols_i, vals_i) = self.row_entries(i);
                for (&j, &wij) in cols_i.iter().zip(vals_i.iter()) {
                    let (cols_j, vals_j) = self.row_entries(j);
                    for (&k, &wjk) in cols_j.iter().zip(vals_j.iter()) {
                        if acc.marks_r[k] != ep {
                            acc.marks_r[k] = ep;
                            acc.vals_r[k] = wij * wjk;
                            acc.touched_r.push(k);
                        } else {
                            acc.vals_r[k] += wij * wjk;
                        }
                    }
                }

                // Contribution to tr(W^3) = sum_k (W^2)_{ik} W_{ki}
                let mut local_mu3 = 0.0_f64;
                let (t_cols_i, t_vals_i) = self.t_row_entries(i);
                for (&k, &wki) in t_cols_i.iter().zip(t_vals_i.iter()) {
                    if acc.marks_r[k] == ep {
                        local_mu3 += acc.vals_r[k] * wki;
                    }
                }

                // Column i of W^2 = row i of (W^T)^2: c_i(k) = sum_j (W^T)_{ij} (W^T)_{jk}
                for (&j, &wji) in t_cols_i.iter().zip(t_vals_i.iter()) {
                    let (t_cols_j, t_vals_j) = self.t_row_entries(j);
                    for (&k, &wkj) in t_cols_j.iter().zip(t_vals_j.iter()) {
                        if acc.marks_c[k] != ep {
                            acc.marks_c[k] = ep;
                            acc.vals_c[k] = wji * wkj;
                            acc.touched_c.push(k);
                        } else {
                            acc.vals_c[k] += wji * wkj;
                        }
                    }
                }

                // Contribution to tr(W^4) = sum_k (W^2)_{ik} (W^2)_{ki}
                let mut local_mu4 = 0.0_f64;
                for &k in &acc.touched_r {
                    if acc.marks_c[k] == ep {
                        local_mu4 += acc.vals_r[k] * acc.vals_c[k];
                    }
                }

                (local_mu3, local_mu4)
            })
            .reduce(|| (0.0, 0.0), |(a3, a4), (b3, b4)| (a3 + b3, a4 + b4));

        [mu0, mu1, mu2, mu3, mu4]
    }
}

// ---------------------------------------------------------------------------
// CSR validation, transpose, standardization, and Ord-similarity helpers
// ---------------------------------------------------------------------------

fn validate_csr_structure(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
) -> SoResult<()> {
    if n == 0 {
        return Err(SoError::InvalidInput(
            "SpatialWeights requires n >= 1".to_owned(),
        ));
    }
    if row_ptr.len() != n + 1 {
        return Err(SoError::DimensionMismatch {
            context: "CSR row_ptr length".to_owned(),
            expected: n + 1,
            actual: row_ptr.len(),
        });
    }
    if col_idx.len() != values.len() {
        return Err(SoError::DimensionMismatch {
            context: "CSR col_idx vs values length".to_owned(),
            expected: col_idx.len(),
            actual: values.len(),
        });
    }
    if row_ptr[0] != 0 || row_ptr[n] != col_idx.len() {
        return Err(SoError::InvalidInput(format!(
            "CSR row_ptr endpoints must be [0, {}], got [{}, {}]",
            col_idx.len(),
            row_ptr[0],
            row_ptr[n]
        )));
    }
    validate_finite_slice("values", values)?;

    for i in 0..n {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        if end < start || end > col_idx.len() {
            return Err(SoError::InvalidInput(format!(
                "CSR invalid row_ptr range [{start}..{end}] at row {i}"
            )));
        }
        let mut prev: Option<usize> = None;
        for &c in &col_idx[start..end] {
            if c >= n {
                return Err(SoError::InvalidInput(format!(
                    "CSR column index {c} out of bounds for n={n} at row {i}"
                )));
            }
            if let Some(p) = prev
                && c <= p
            {
                return Err(SoError::InvalidInput(format!(
                    "CSR column indices must be strictly increasing in row {i} (got {p} then {c})"
                )));
            }
            prev = Some(c);
        }
    }
    Ok(())
}

fn transpose_csr(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    values: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = values.len();
    let mut counts = vec![0usize; n];
    for &c in col_idx {
        counts[c] += 1;
    }
    let mut t_row_ptr = Vec::with_capacity(n + 1);
    t_row_ptr.push(0);
    let mut acc = 0usize;
    for &cnt in &counts {
        acc += cnt;
        t_row_ptr.push(acc);
    }

    let mut t_col_idx = vec![0usize; nnz];
    let mut t_values = vec![0.0_f64; nnz];
    let mut next_pos = t_row_ptr[..n].to_vec();

    for i in 0..n {
        for idx in row_ptr[i]..row_ptr[i + 1] {
            let j = col_idx[idx];
            let pos = next_pos[j];
            t_col_idx[pos] = i;
            t_values[pos] = values[idx];
            next_pos[j] = pos + 1;
        }
    }
    (t_row_ptr, t_col_idx, t_values)
}

fn standardize_csr_values(
    n: usize,
    row_ptr: &[usize],
    _col_idx: &[usize],
    raw: &[f64],
    style: WeightStyle,
    island_policy: IslandPolicy,
    known_symmetric: bool,
) -> SoResult<(Vec<f64>, Option<Vec<f64>>)> {
    let mut row_sums = vec![0.0_f64; n];
    let mut row_l2 = vec![0.0_f64; n];
    let mut n_non_island = 0usize;

    for i in 0..n {
        let s = row_ptr[i];
        let e = row_ptr[i + 1];
        let mut sum = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for &v in &raw[s..e] {
            sum += v;
            sum_sq += v * v;
        }
        row_sums[i] = sum;
        row_l2[i] = sum_sq.sqrt();
        if e > s && sum != 0.0 {
            n_non_island += 1;
        }
    }

    if matches!(island_policy, IslandPolicy::Error) && n_non_island < n {
        let islands: Vec<String> = (0..n)
            .filter(|&i| row_ptr[i] == row_ptr[i + 1] || row_sums[i] == 0.0)
            .take(10)
            .map(|i| i.to_string())
            .collect();
        return Err(SoError::InvalidInput(format!(
            "SpatialWeights contains {} island(s) under IslandPolicy::Error: [{}]",
            n - n_non_island,
            islands.join(", ")
        )));
    }

    let n_eff_f = n_non_island as f64;
    let mut out = raw.to_vec();
    let provenance_d = match style {
        WeightStyle::Binary => {
            if known_symmetric {
                Some(vec![1.0_f64; n])
            } else {
                None
            }
        }
        WeightStyle::Row => {
            let mut d_vec = vec![1.0_f64; n];
            for i in 0..n {
                let r = row_sums[i];
                if r != 0.0 {
                    if r < 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "WeightStyle::Row requires positive row sums for non-islands, got {r} at row {i}"
                        )));
                    }
                    let inv_r = 1.0 / r;
                    for slot in &mut out[row_ptr[i]..row_ptr[i + 1]] {
                        *slot *= inv_r;
                    }
                    d_vec[i] = r;
                }
            }
            if known_symmetric { Some(d_vec) } else { None }
        }
        WeightStyle::Global => {
            let total: f64 = row_sums.iter().sum();
            if total > 0.0 {
                let scale = n_eff_f / total;
                for slot in &mut out {
                    *slot *= scale;
                }
            }
            if known_symmetric {
                Some(vec![1.0_f64; n])
            } else {
                None
            }
        }
        WeightStyle::VarianceStabilizing => {
            let mut q_total = 0.0_f64;
            for i in 0..n {
                if row_l2[i] > 0.0 {
                    q_total += row_sums[i] / row_l2[i];
                }
            }
            let mut d_vec = vec![1.0_f64; n];
            if q_total > 0.0 && n_non_island > 0 {
                let global_scale = n_eff_f / q_total;
                for i in 0..n {
                    let qi = row_l2[i];
                    if qi > 0.0 {
                        let factor = global_scale / qi;
                        for slot in &mut out[row_ptr[i]..row_ptr[i + 1]] {
                            *slot *= factor;
                        }
                        d_vec[i] = (q_total / n_eff_f) * qi;
                    }
                }
            }
            if known_symmetric { Some(d_vec) } else { None }
        }
    };

    Ok((out, provenance_d))
}

#[derive(Clone, Copy)]
struct CsrRef<'a> {
    row_ptr: &'a [usize],
    col_idx: &'a [usize],
    values: &'a [f64],
}

fn build_ord_similarity_from_d(
    n: usize,
    w: CsrRef<'_>,
    wt: CsrRef<'_>,
    d_vec: &[f64],
) -> SoResult<Option<OrdSymSimilarity>> {
    let mut d_sqrt = Vec::with_capacity(n);
    let mut d_inv_sqrt = Vec::with_capacity(n);
    for &di in d_vec {
        if !di.is_finite() || di <= 0.0 {
            return Ok(None);
        }
        let s = di.sqrt();
        d_sqrt.push(s);
        d_inv_sqrt.push(1.0 / s);
    }

    // Build bit-symmetric \tilde{W} entries: \tilde{W}_{ij} = sgn(W_{ij}) * sqrt(W_{ij} W_{ji})
    // and strictly lower-triangle CSC (`row >= col`) for `sparse_spd_trace_ainv_b_with_workspace`.
    let mut w_tilde_row_ptr = Vec::with_capacity(n + 1);
    let mut w_tilde_col_idx = Vec::with_capacity(w.values.len());
    let mut w_tilde_values = Vec::with_capacity(w.values.len());
    let mut lower_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(w.values.len() / 2 + n);
    w_tilde_row_ptr.push(0);

    for i in 0..n {
        let cols_w = &w.col_idx[w.row_ptr[i]..w.row_ptr[i + 1]];
        let vals_w = &w.values[w.row_ptr[i]..w.row_ptr[i + 1]];
        let cols_t = &wt.col_idx[wt.row_ptr[i]..wt.row_ptr[i + 1]];
        let vals_t = &wt.values[wt.row_ptr[i]..wt.row_ptr[i + 1]];

        if cols_w.len() != cols_t.len() {
            return Ok(None);
        }
        for ((&j, &wij), (&jt, &wji)) in cols_w
            .iter()
            .zip(vals_w.iter())
            .zip(cols_t.iter().zip(vals_t.iter()))
        {
            if j != jt {
                return Ok(None);
            }
            if wij == 0.0 && wji == 0.0 {
                continue;
            }
            let prod = wij * wji;
            if prod <= 0.0 {
                return Ok(None);
            }
            let lhs = d_vec[i] * wij;
            let rhs = d_vec[j] * wji;
            let scale = lhs.abs().max(rhs.abs()).max(1e-300);
            if (lhs - rhs).abs() > 1e-11 * scale {
                return Ok(None);
            }
            let wt_val = prod.sqrt().copysign(wij);
            w_tilde_col_idx.push(j);
            w_tilde_values.push(wt_val);
            if i >= j {
                lower_triplets.push((i, j, wt_val));
            }
        }
        w_tilde_row_ptr.push(w_tilde_col_idx.len());
    }

    let w_tilde_lower_csc = SparseCsc::from_triplets(n, n, &lower_triplets)?;
    Ok(Some(OrdSymSimilarity {
        d_sqrt,
        d_inv_sqrt,
        w_tilde_lower_csc,
        w_tilde_row_ptr,
        w_tilde_col_idx,
        w_tilde_values,
    }))
}

/// Kolmogorov cycle-consistency BFS recovering positive diagonal $D$ with $d_u W_{uv} = d_v W_{vu}$.
///
/// Exact edge update: $\ell_v = \ell_u + \ln(W_{uv} / W_{vu})$ since $d_v / d_u = W_{uv} / W_{vu}$.
fn detect_ord_similarity_bfs(
    n: usize,
    w: CsrRef<'_>,
    wt: CsrRef<'_>,
) -> SoResult<Option<OrdSymSimilarity>> {
    // 1. Verify structural and sign symmetry.
    for i in 0..n {
        let cols_w = &w.col_idx[w.row_ptr[i]..w.row_ptr[i + 1]];
        let vals_w = &w.values[w.row_ptr[i]..w.row_ptr[i + 1]];
        let cols_t = &wt.col_idx[wt.row_ptr[i]..wt.row_ptr[i + 1]];
        let vals_t = &wt.values[wt.row_ptr[i]..wt.row_ptr[i + 1]];
        if cols_w.len() != cols_t.len() {
            return Ok(None);
        }
        for ((&j, &wij), (&jt, &wji)) in cols_w
            .iter()
            .zip(vals_w.iter())
            .zip(cols_t.iter().zip(vals_t.iter()))
        {
            if j != jt {
                return Ok(None);
            }
            if (wij != 0.0 || wji != 0.0) && wij * wji <= 0.0 {
                return Ok(None);
            }
        }
    }

    // 2. BFS per connected component in log space: ell_v = ell_u + ln(W_{uv} / W_{vu}).
    let mut visited = vec![false; n];
    let mut ell = vec![0.0_f64; n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut comp_nodes: Vec<usize> = Vec::new();

    for root in 0..n {
        if visited[root] {
            continue;
        }
        visited[root] = true;
        ell[root] = 0.0;
        queue.push_back(root);
        comp_nodes.clear();
        comp_nodes.push(root);

        while let Some(u) = queue.pop_front() {
            let cols_w = &w.col_idx[w.row_ptr[u]..w.row_ptr[u + 1]];
            let vals_w = &w.values[w.row_ptr[u]..w.row_ptr[u + 1]];
            let vals_t = &wt.values[wt.row_ptr[u]..wt.row_ptr[u + 1]];
            for ((&v, &w_uv), &w_vu) in cols_w.iter().zip(vals_w.iter()).zip(vals_t.iter()) {
                if u == v || w_uv == 0.0 {
                    continue;
                }
                let expected_ell_v = ell[u] + (w_uv / w_vu).ln();
                if !expected_ell_v.is_finite() {
                    return Ok(None);
                }
                if !visited[v] {
                    visited[v] = true;
                    ell[v] = expected_ell_v;
                    queue.push_back(v);
                    comp_nodes.push(v);
                } else if (ell[v] - expected_ell_v).abs() > 1e-10 {
                    return Ok(None);
                }
            }
        }

        // Center log-scales per connected component to prevent exp overflow/underflow.
        let mean_ell = comp_nodes.iter().map(|&u| ell[u]).sum::<f64>() / (comp_nodes.len() as f64);
        for &u in &comp_nodes {
            ell[u] -= mean_ell;
        }
    }

    let d_vec: Vec<f64> = ell.iter().map(|&lv| lv.exp()).collect();
    if d_vec.iter().any(|&d| !d.is_finite() || d <= 0.0) {
        return Ok(None);
    }
    build_ord_similarity_from_d(n, w, wt, &d_vec)
}

fn adjacency_to_binary_csr(n: usize, adj: &mut [Vec<usize>]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for (i, nbrs) in adj.iter_mut().enumerate().take(n) {
        nbrs.sort_unstable();
        nbrs.dedup();
        for &j in nbrs.iter() {
            if j != i {
                col_idx.push(j);
                values.push(1.0);
            }
        }
        row_ptr.push(col_idx.len());
    }
    (row_ptr, col_idx, values)
}

fn idw_weight(dist: f64, alpha: f64, floor: f64, i: usize, j: usize) -> SoResult<f64> {
    let d_eff = if dist <= 0.0 {
        if floor > 0.0 {
            floor
        } else {
            return Err(SoError::InvalidInput(format!(
                "SpatialWeights::from_idw encountered co-located points ({i}, {j}) with zero distance; supply min_dist_floor > 0 to override"
            )));
        }
    } else if floor > 0.0 {
        dist.max(floor)
    } else {
        dist
    };
    let w = d_eff.powf(-alpha);
    if !w.is_finite() {
        return Err(SoError::NumericalInstability(format!(
            "SpatialWeights::from_idw weight overflow for distance {d_eff:.3e}, alpha={alpha}"
        )));
    }
    Ok(w)
}

// ---------------------------------------------------------------------------
// Polygon geometry helpers (Rook / Queen contiguity)
// ---------------------------------------------------------------------------

struct PolygonGeom {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    vertices: Vec<[f64; 2]>,
    segments: Vec<([f64; 2], [f64; 2])>,
}

impl PolygonGeom {
    fn from_ring(ring: &[[f64; 2]], snap_tol: f64) -> Self {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &p in ring {
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }

        let mut segments = Vec::with_capacity(ring.len());
        for w in ring.windows(2) {
            if sq_dist_2d(w[0], w[1]) > 0.0 {
                segments.push((w[0], w[1]));
            }
        }
        if let (Some(&first), Some(&last)) = (ring.first(), ring.last())
            && sq_dist_2d(last, first) > 0.0
        {
            segments.push((last, first));
        }

        Self {
            min_x: min_x - snap_tol,
            max_x: max_x + snap_tol,
            min_y: min_y - snap_tol,
            max_y: max_y + snap_tol,
            vertices: ring.to_vec(),
            segments,
        }
    }
}

#[inline]
fn sq_dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    dx * dx + dy * dy
}

#[inline]
fn point_to_segment_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len_sq = vx * vx + vy * vy;
    if len_sq <= 0.0 {
        return sq_dist_2d(p, a);
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len_sq).clamp(0.0, 1.0);
    let proj = [a[0] + t * vx, a[1] + t * vy];
    sq_dist_2d(p, proj)
}

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn segments_intersect_or_close(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
    tol_sq: f64,
) -> bool {
    if point_to_segment_dist_sq(a0, b0, b1) <= tol_sq
        || point_to_segment_dist_sq(a1, b0, b1) <= tol_sq
        || point_to_segment_dist_sq(b0, a0, a1) <= tol_sq
        || point_to_segment_dist_sq(b1, a0, a1) <= tol_sq
    {
        return true;
    }
    let d1 = cross_2d(a0, a1, b0);
    let d2 = cross_2d(a0, a1, b1);
    let d3 = cross_2d(b0, b1, a0);
    let d4 = cross_2d(b0, b1, a1);
    ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
}

fn segments_share_collinear_overlap(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
    snap_tol: f64,
) -> bool {
    let ux = a1[0] - a0[0];
    let uy = a1[1] - a0[1];
    let la = (ux * ux + uy * uy).sqrt();
    if la <= snap_tol {
        return false;
    }
    let inv_la = 1.0 / la;
    let hx = ux * inv_la;
    let hy = uy * inv_la;

    let t0 = (b0[0] - a0[0]) * hx + (b0[1] - a0[1]) * hy;
    let t1 = (b1[0] - a0[0]) * hx + (b1[1] - a0[1]) * hy;
    let t_min_b = t0.min(t1);
    let t_max_b = t0.max(t1);

    let ov_lo = 0.0_f64.max(t_min_b);
    let ov_hi = la.min(t_max_b);
    if ov_hi - ov_lo <= snap_tol {
        return false;
    }

    let dt = t1 - t0;
    if dt.abs() <= 1e-15 {
        return false;
    }
    let check_point = |t_val: f64| -> bool {
        let s = ((t_val - t0) / dt).clamp(0.0, 1.0);
        let px = b0[0] + s * (b1[0] - b0[0]);
        let py = b0[1] + s * (b1[1] - b0[1]);
        let perp = ((px - a0[0]) * hy - (py - a0[1]) * hx).abs();
        perp <= snap_tol + 1e-12
    };
    check_point(ov_lo) && check_point(ov_hi)
}

fn polygons_contiguous(
    a: &PolygonGeom,
    b: &PolygonGeom,
    contiguity: Contiguity,
    snap_tol: f64,
) -> bool {
    match contiguity {
        Contiguity::Queen => {
            let tol_sq = snap_tol * snap_tol;
            for &va in &a.vertices {
                for &vb in &b.vertices {
                    if sq_dist_2d(va, vb) <= tol_sq {
                        return true;
                    }
                }
            }
            for &(a0, a1) in &a.segments {
                for &(b0, b1) in &b.segments {
                    if segments_intersect_or_close(a0, a1, b0, b1, tol_sq) {
                        return true;
                    }
                }
            }
            false
        }
        Contiguity::Rook => {
            for &(a0, a1) in &a.segments {
                for &(b0, b1) in &b.segments {
                    if segments_share_collinear_overlap(a0, a1, b0, b1, snap_tol) {
                        return true;
                    }
                }
            }
            false
        }
    }
}

// ---------------------------------------------------------------------------
// Static median-split KD-tree & uniform grid spatial hash
// ---------------------------------------------------------------------------

pub(crate) fn extract_flat_coords(coords: MatRef<'_, f64>) -> Vec<f64> {
    let n = coords.nrows();
    let d = coords.ncols();
    let mut out = Vec::with_capacity(n * d);
    for i in 0..n {
        for j in 0..d {
            out.push(coords[(i, j)]);
        }
    }
    out
}

#[inline]
pub(crate) fn sq_dist_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = x - y;
        acc += diff * diff;
    }
    acc
}

struct KdNode {
    point_idx: usize,
    axis: usize,
    split_val: f64,
    left: Option<usize>,
    right: Option<usize>,
}

struct KdTree<'a> {
    coords: &'a [f64],
    dim: usize,
    nodes: Vec<KdNode>,
    root: Option<usize>,
}

impl<'a> KdTree<'a> {
    fn build(coords: &'a [f64], n: usize, dim: usize) -> Self {
        let mut indices: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::with_capacity(n);
        let root = Self::build_rec(coords, dim, &mut indices, 0, &mut nodes);
        Self {
            coords,
            dim,
            nodes,
            root,
        }
    }

    fn build_rec(
        coords: &[f64],
        dim: usize,
        indices: &mut [usize],
        depth: usize,
        nodes: &mut Vec<KdNode>,
    ) -> Option<usize> {
        if indices.is_empty() {
            return None;
        }
        let axis = depth % dim;
        let mid = indices.len() / 2;
        indices.select_nth_unstable_by(mid, |&a, &b| {
            let va = coords[a * dim + axis];
            let vb = coords[b * dim + axis];
            va.total_cmp(&vb).then_with(|| a.cmp(&b))
        });
        let point_idx = indices[mid];
        let split_val = coords[point_idx * dim + axis];
        let node_id = nodes.len();
        nodes.push(KdNode {
            point_idx,
            axis,
            split_val,
            left: None,
            right: None,
        });
        let (left_slice, rest) = indices.split_at_mut(mid);
        let right_slice = &mut rest[1..];
        let left = Self::build_rec(coords, dim, left_slice, depth + 1, nodes);
        let right = Self::build_rec(coords, dim, right_slice, depth + 1, nodes);
        nodes[node_id].left = left;
        nodes[node_id].right = right;
        Some(node_id)
    }

    /// Return exact `k` nearest neighbors excluding `exclude_idx`, with deterministic
    /// `(d_sq.total_cmp, idx.cmp)` tie breaking.
    fn knn_excluding(&self, query: &[f64], exclude_idx: usize, k: usize) -> Vec<usize> {
        // Max-oriented bounded buffer of (dist_sq, idx) kept sorted by (dist_sq, idx).
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        if let Some(r) = self.root {
            stack.push(r);
        }
        while let Some(nid) = stack.pop() {
            let node = &self.nodes[nid];
            let pidx = node.point_idx;
            if pidx != exclude_idx {
                let d_sq =
                    sq_dist_slice(query, &self.coords[pidx * self.dim..(pidx + 1) * self.dim]);
                let cand = (d_sq, pidx);
                let should_insert = if best.len() < k {
                    true
                } else {
                    let worst = best[k - 1];
                    cand.0
                        .total_cmp(&worst.0)
                        .then_with(|| cand.1.cmp(&worst.1))
                        .is_lt()
                };
                if should_insert {
                    let pos = best.partition_point(|&(bd, bi)| {
                        bd.total_cmp(&cand.0).then_with(|| bi.cmp(&cand.1)).is_lt()
                    });
                    best.insert(pos, cand);
                    if best.len() > k {
                        best.pop();
                    }
                }
            }

            let diff = query[node.axis] - node.split_val;
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };

            let worst_d_sq = if best.len() < k {
                f64::INFINITY
            } else {
                best[k - 1].0
            };
            // Push `far` first so `near` is popped first.
            if let Some(f) = far
                && diff * diff <= worst_d_sq
            {
                stack.push(f);
            }
            if let Some(nr) = near {
                stack.push(nr);
            }
        }
        best.into_iter().map(|(_, idx)| idx).collect()
    }

    fn radius_excluding(
        &self,
        query: &[f64],
        exclude_idx: usize,
        max_d_sq: f64,
    ) -> Vec<(usize, f64)> {
        let mut hits = Vec::new();
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        if let Some(r) = self.root {
            stack.push(r);
        }
        while let Some(nid) = stack.pop() {
            let node = &self.nodes[nid];
            let pidx = node.point_idx;
            if pidx != exclude_idx {
                let d_sq =
                    sq_dist_slice(query, &self.coords[pidx * self.dim..(pidx + 1) * self.dim]);
                if d_sq <= max_d_sq {
                    hits.push((pidx, d_sq));
                }
            }
            let diff = query[node.axis] - node.split_val;
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            if let Some(f) = far
                && diff * diff <= max_d_sq
            {
                stack.push(f);
            }
            if let Some(nr) = near {
                stack.push(nr);
            }
        }
        hits
    }
}

fn cell_key(pt: &[f64], inv_cell: f64) -> [i64; 3] {
    let mut k = [0_i64; 3];
    for (slot, &v) in k.iter_mut().zip(pt.iter()).take(3) {
        *slot = (v * inv_cell).floor() as i64;
    }
    k
}

fn radius_neighbors_grid<F>(
    flat_coords: &[f64],
    n: usize,
    d: usize,
    d_max: f64,
    accept: F,
) -> Vec<Vec<usize>>
where
    F: Fn(f64) -> bool + Sync,
{
    let inv_cell = 1.0 / d_max;
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::with_capacity(n);
    for i in 0..n {
        let key = cell_key(&flat_coords[i * d..(i + 1) * d], inv_cell);
        grid.entry(key).or_default().push(i);
    }

    let mut offsets: Vec<[i64; 3]> = Vec::new();
    let r0 = -1_i64..=1_i64;
    let r1 = if d >= 2 {
        -1_i64..=1_i64
    } else {
        0_i64..=0_i64
    };
    let r2 = if d >= 3 {
        -1_i64..=1_i64
    } else {
        0_i64..=0_i64
    };
    for dx in r0 {
        for dy in r1.clone() {
            for dz in r2.clone() {
                offsets.push([dx, dy, dz]);
            }
        }
    }

    (0..n)
        .into_par_iter()
        .map(|i| {
            let qi = &flat_coords[i * d..(i + 1) * d];
            let base = cell_key(qi, inv_cell);
            let mut nbrs = Vec::new();
            for off in &offsets {
                let k = [base[0] + off[0], base[1] + off[1], base[2] + off[2]];
                if let Some(bucket) = grid.get(&k) {
                    for &j in bucket {
                        if j == i {
                            continue;
                        }
                        let qj = &flat_coords[j * d..(j + 1) * d];
                        let dist_sq = sq_dist_slice(qi, qj);
                        if accept(dist_sq) {
                            nbrs.push(j);
                        }
                    }
                }
            }
            nbrs
        })
        .collect()
}
