//! Exact two-pass reverse-marked Hessian sparsity detection (hybrid inline `SmallIdxSet`
//! / Hovland 2024 512-bit 3-hash SplitMix64 Bloom filter) and Powell–Toint direct symmetric
//! star coloring for sparse Hessian assembly and $O(C \cdot |G|)$ third-order `Dual2`
//! contractions.

use so_core::{SoError, SoResult};

use crate::graph::{CompiledGraph, CompiledOp, EvalWorkspace};

/// Maximum inline cardinality of an exact sorted [`SmallIdxSet`] before promoting to a
/// 512-bit 3-hash SplitMix64 Bloom filter (Hovland 2024).
const SMALL_SET_CAP: usize = 64;

/// Sentinel value marking an uncolored vertex during greedy star coloring.
const UNCOLORED: usize = usize::MAX;

/// Inline sorted set of up to 64 local subspace indices (`u32`).
#[derive(Clone)]
struct SmallIdxSet {
    len: usize,
    data: [u32; SMALL_SET_CAP],
}

impl SmallIdxSet {
    #[inline]
    fn singleton(idx: u32) -> Self {
        let mut data = [0_u32; SMALL_SET_CAP];
        data[0] = idx;
        Self { len: 1, data }
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.data[..self.len]
    }

    fn to_bloom(&self) -> [u64; 8] {
        let mut bits = [0_u64; 8];
        for &idx in self.as_slice() {
            bloom_insert(&mut bits, idx as usize);
        }
        bits
    }
}

/// SplitMix64 mixing function for 3-hash 512-bit Bloom filter indices.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
const fn bloom_hashes(idx: usize) -> (usize, usize, usize) {
    let h = splitmix64(idx as u64);
    let b0 = (h & 511) as usize;
    let b1 = ((h >> 9) & 511) as usize;
    let b2 = ((h >> 18) & 511) as usize;
    (b0, b1, b2)
}

#[inline]
fn bloom_insert(bits: &mut [u64; 8], idx: usize) {
    let (b0, b1, b2) = bloom_hashes(idx);
    bits[b0 >> 6] |= 1_u64 << (b0 & 63);
    bits[b1 >> 6] |= 1_u64 << (b1 & 63);
    bits[b2 >> 6] |= 1_u64 << (b2 & 63);
}

#[inline]
fn bloom_contains(bits: &[u64; 8], idx: usize) -> bool {
    let (b0, b1, b2) = bloom_hashes(idx);
    (bits[b0 >> 6] & (1_u64 << (b0 & 63))) != 0
        && (bits[b1 >> 6] & (1_u64 << (b1 & 63))) != 0
        && (bits[b2 >> 6] & (1_u64 << (b2 & 63))) != 0
}

/// Hybrid exact/Bloom dependency set with zero false negatives.
#[derive(Clone, Default)]
enum DepSet {
    #[default]
    Empty,
    Small(SmallIdxSet),
    Bloom([u64; 8]),
}

impl DepSet {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn union_with(&mut self, other: &Self) {
        match other {
            Self::Empty => {}
            Self::Small(o) => match self {
                Self::Empty => *self = Self::Small(o.clone()),
                Self::Small(s) => {
                    let mut merged = [0_u32; SMALL_SET_CAP];
                    let mut out_len = 0usize;
                    let a = s.as_slice();
                    let b = o.as_slice();
                    let (mut i, mut j) = (0usize, 0usize);
                    let mut overflow = false;
                    while i < a.len() && j < b.len() {
                        let next = if a[i] < b[j] {
                            let v = a[i];
                            i += 1;
                            v
                        } else if b[j] < a[i] {
                            let v = b[j];
                            j += 1;
                            v
                        } else {
                            let v = a[i];
                            i += 1;
                            j += 1;
                            v
                        };
                        if out_len == SMALL_SET_CAP {
                            overflow = true;
                            break;
                        }
                        merged[out_len] = next;
                        out_len += 1;
                    }
                    if !overflow {
                        while i < a.len() {
                            if out_len == SMALL_SET_CAP {
                                overflow = true;
                                break;
                            }
                            merged[out_len] = a[i];
                            out_len += 1;
                            i += 1;
                        }
                    }
                    if !overflow {
                        while j < b.len() {
                            if out_len == SMALL_SET_CAP {
                                overflow = true;
                                break;
                            }
                            merged[out_len] = b[j];
                            out_len += 1;
                            j += 1;
                        }
                    }
                    if overflow {
                        let mut bits = s.to_bloom();
                        for &v in b {
                            bloom_insert(&mut bits, v as usize);
                        }
                        *self = Self::Bloom(bits);
                    } else {
                        s.len = out_len;
                        s.data[..out_len].copy_from_slice(&merged[..out_len]);
                    }
                }
                Self::Bloom(bits) => {
                    for &v in o.as_slice() {
                        bloom_insert(bits, v as usize);
                    }
                }
            },
            Self::Bloom(obits) => match self {
                Self::Empty => *self = Self::Bloom(*obits),
                Self::Small(s) => {
                    let mut bits = *obits;
                    for &v in s.as_slice() {
                        bloom_insert(&mut bits, v as usize);
                    }
                    *self = Self::Bloom(bits);
                }
                Self::Bloom(bits) => {
                    for (dst, &src) in bits.iter_mut().zip(obits.iter()) {
                        *dst |= src;
                    }
                }
            },
        }
    }

    fn collect_indices(&self, dim: usize, out: &mut Vec<usize>) {
        out.clear();
        match self {
            Self::Empty => {}
            Self::Small(s) => {
                out.extend(s.as_slice().iter().map(|&v| v as usize));
            }
            Self::Bloom(bits) => {
                for idx in 0..dim {
                    if bloom_contains(bits, idx) {
                        out.push(idx);
                    }
                }
            }
        }
    }
}

/// Symmetric Hessian sparsity pattern on a `dim`-dimensional parameter subspace.
///
/// Always includes all diagonal entries `(i, i)` (`0 <= i < dim`) alongside the detected
/// off-diagonal symmetric structure in both lower-triangle CSC form and sorted undirected
/// adjacency lists.
#[derive(Debug, Clone)]
pub struct SparseHessianPattern {
    dim: usize,
    lower_col_ptr: Vec<usize>,
    lower_row_idx: Vec<usize>,
    adj: Vec<Vec<usize>>,
}

impl SparseHessianPattern {
    /// Construct a symmetric sparsity pattern directly from off-diagonal undirected edges
    /// `(u, v)` (`u < dim`, `v < dim`; self-loops and duplicate edges are normalized away,
    /// while all diagonal entries `(i, i)` are always included in the lower-triangle CSC).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any vertex index is `>= dim`.
    pub fn from_symmetric_edges(dim: usize, edges: &[(usize, usize)]) -> SoResult<Self> {
        let mut lower_off: Vec<Vec<usize>> = vec![Vec::new(); dim];
        for &(u, v) in edges {
            if u >= dim || v >= dim {
                return Err(SoError::InvalidInput(format!(
                    "SparseHessianPattern::from_symmetric_edges: edge ({u}, {v}) out of bounds for dim={dim}"
                )));
            }
            if u != v {
                let lo = u.min(v);
                let hi = u.max(v);
                lower_off[lo].push(hi);
            }
        }
        Ok(Self::from_lower_off_adj(dim, lower_off))
    }

    fn from_lower_off_adj(dim: usize, mut lower_off: Vec<Vec<usize>>) -> Self {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); dim];
        let mut lower_col_ptr = Vec::with_capacity(dim + 1);
        lower_col_ptr.push(0);
        let mut lower_row_idx = Vec::new();

        for col in 0..dim {
            lower_off[col].sort_unstable();
            lower_off[col].dedup();
            // Diagonal always comes first in column `col` (strictly increasing rows `>= col`).
            lower_row_idx.push(col);
            for &row in &lower_off[col] {
                lower_row_idx.push(row);
                adj[col].push(row);
                adj[row].push(col);
            }
            lower_col_ptr.push(lower_row_idx.len());
        }
        for nbrs in &mut adj {
            nbrs.sort_unstable();
        }

        Self {
            dim,
            lower_col_ptr,
            lower_row_idx,
            adj,
        }
    }

    /// Subspace dimension $d_u$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Number of stored lower-triangle CSC entries (including all $d_u$ diagonals).
    #[inline]
    #[must_use]
    pub fn lower_nnz(&self) -> usize {
        self.lower_row_idx.len()
    }

    /// Number of undirected off-diagonal edges.
    #[inline]
    #[must_use]
    pub fn n_off_diag_edges(&self) -> usize {
        self.lower_row_idx.len().saturating_sub(self.dim)
    }

    /// Lower-triangle CSC column pointers (length `dim + 1`).
    #[inline]
    #[must_use]
    pub fn lower_col_ptr(&self) -> &[usize] {
        &self.lower_col_ptr
    }

    /// Lower-triangle CSC row indices (strictly increasing per column, starting with diagonal `col`).
    #[inline]
    #[must_use]
    pub fn lower_row_idx(&self) -> &[usize] {
        &self.lower_row_idx
    }

    /// Sorted off-diagonal neighbor list of vertex `u`.
    #[inline]
    #[must_use]
    pub fn neighbors(&self, u: usize) -> &[usize] {
        &self.adj[u]
    }
}

/// Direct recovery descriptor mapping one lower-triangle CSC entry `(row, col)` (`row >= col`)
/// to the exact HVP color sweep and row index from which it is read directly (and equally to
/// the exact `Dual2` seed slot `(color, read_row)` for `SelInv` trace contractions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectRecoveryEntry {
    /// Destination offset in the fixed lower-triangle CSC value buffer (`0..lower_nnz`).
    pub csc_pos: usize,
    /// Lower-triangle matrix row (`row >= col`).
    pub row: usize,
    /// Lower-triangle matrix column (`col <= row`).
    pub col: usize,
    /// Row index to read from HVP $y^{(\text{color})}$ (and to seed into $w^{(\text{color})}$).
    pub read_row: usize,
}

/// Powell–Toint direct symmetric star coloring and precomputed zero-allocation recovery tables.
#[derive(Debug, Clone)]
pub struct SymmetricStarColoring {
    dim: usize,
    n_colors: usize,
    colors: Vec<usize>,
    color_vertices: Vec<Vec<usize>>,
    color_recoveries: Vec<Vec<DirectRecoveryEntry>>,
    lower_nnz: usize,
}

impl SymmetricStarColoring {
    /// Subspace dimension $d_u$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Chromatic number $C$ (number of HVP / `Dual2` sweeps required).
    #[inline]
    #[must_use]
    pub const fn n_colors(&self) -> usize {
        self.n_colors
    }

    /// Vertex color assignment `colors[u] in 0..n_colors`.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[usize] {
        &self.colors
    }

    /// Vertices belonging to color `q` (`0 <= q < n_colors`).
    #[inline]
    #[must_use]
    pub fn vertices_of_color(&self, q: usize) -> &[usize] {
        &self.color_vertices[q]
    }

    /// Direct lower-triangle recovery entries associated with color sweep `q`.
    #[inline]
    #[must_use]
    pub fn recoveries_of_color(&self, q: usize) -> &[DirectRecoveryEntry] {
        &self.color_recoveries[q]
    }

    /// Number of lower-triangle CSC entries covered by this coloring.
    #[inline]
    #[must_use]
    pub const fn lower_nnz(&self) -> usize {
        self.lower_nnz
    }

    /// Assemble the exact lower-triangle CSC values of $\nabla^2_{uu} f(x)$ (or
    /// $-\nabla^2_{uu} f(x)$ when `negate == true`) directly into `lower_values` using
    /// $C$ colored `CompiledGraph::eval_hvp` sweeps with **zero heap allocations**.
    ///
    /// `tangent_buf` must have length `graph.n_params()` and is reset to `0.0` before return.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] on buffer length mismatch, or propagates
    /// errors from [`CompiledGraph::eval_hvp`].
    #[allow(
        clippy::too_many_arguments,
        reason = "zero-allocation colored Hessian assembly borrows pre-allocated graph, subspace, tangent, and output buffers"
    )]
    pub fn eval_lower_hessian_values_into(
        &self,
        graph: &CompiledGraph,
        params: &[f64],
        subspace: &[usize],
        negate: bool,
        eval_ws: &mut EvalWorkspace,
        tangent_buf: &mut [f64],
        lower_values: &mut [f64],
    ) -> SoResult<()> {
        if subspace.len() != self.dim {
            return Err(SoError::DimensionMismatch {
                context: "SymmetricStarColoring subspace length".to_owned(),
                expected: self.dim,
                actual: subspace.len(),
            });
        }
        if tangent_buf.len() != graph.n_params() {
            return Err(SoError::DimensionMismatch {
                context: "SymmetricStarColoring tangent_buf length".to_owned(),
                expected: graph.n_params(),
                actual: tangent_buf.len(),
            });
        }
        if lower_values.len() != self.lower_nnz {
            return Err(SoError::DimensionMismatch {
                context: "SymmetricStarColoring lower_values length".to_owned(),
                expected: self.lower_nnz,
                actual: lower_values.len(),
            });
        }

        tangent_buf.fill(0.0);
        let sign = if negate { -1.0_f64 } else { 1.0_f64 };

        for q in 0..self.n_colors {
            for &u in &self.color_vertices[q] {
                tangent_buf[subspace[u]] = 1.0;
            }
            let res = graph.eval_hvp(params, tangent_buf, eval_ws);
            for &u in &self.color_vertices[q] {
                tangent_buf[subspace[u]] = 0.0;
            }
            let (_, _, hvp) = res?;
            for entry in &self.color_recoveries[q] {
                lower_values[entry.csc_pos] = sign * hvp[subspace[entry.read_row]];
            }
        }
        Ok(())
    }
}

/// Compute a Powell–Toint direct symmetric star coloring of `pattern` using decreasing-degree
/// vertex ordering `(-deg(u), u)`.
///
/// Guarantees:
/// 1. Proper distance-1 coloring ($c(u) \ne c(v)$ for all off-diagonal edges $\{u, v\}$),
///    isolating every diagonal entry $H_{i, i}$; and
/// 2. Star coloring (no 2-colored $P_4$), ensuring every off-diagonal edge $\{u, v\}$ is
///    directly isolated in row $u$ or row $v$.
///
/// # Errors
///
/// Returns [`SoError::NumericalInstability`] if the internal star-coloring invariant check fails.
pub fn powell_toint_star_coloring(
    pattern: &SparseHessianPattern,
) -> SoResult<SymmetricStarColoring> {
    let n = pattern.dim();
    if n == 0 {
        return Ok(SymmetricStarColoring {
            dim: 0,
            n_colors: 0,
            colors: Vec::new(),
            color_vertices: Vec::new(),
            color_recoveries: Vec::new(),
            lower_nnz: 0,
        });
    }

    // Decreasing-degree tie-broken by original index: `(-deg(u), u)`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| {
        pattern
            .neighbors(b)
            .len()
            .cmp(&pattern.neighbors(a).len())
            .then_with(|| a.cmp(&b))
    });

    let mut colors = vec![UNCOLORED; n];
    // Per colored vertex `u`: list of `(color, count, first_neighbor)` among colored neighbors.
    let mut nbr_colors: Vec<Vec<(usize, u32, usize)>> = vec![Vec::new(); n];
    // Per colored vertex `w`: set of colors `k` Case-A forbidden for future neighbors of `w`
    // (there exists `x in N(w)` with `c(x) = k` that has >= 2 colored neighbors of color `c(w)`).
    let mut hub_forbidden: Vec<Vec<usize>> = vec![Vec::new(); n];

    let mut n_colors = 0usize;
    let mut forbidden_stamp: Vec<u32> = Vec::with_capacity(16);
    let mut seen_color_stamp: Vec<u32> = Vec::with_capacity(16);
    let mut seen_color_first: Vec<usize> = Vec::with_capacity(16);
    let mut stamp: u32 = 0;

    let ensure_color_slots = |c: usize,
                              forbidden_stamp: &mut Vec<u32>,
                              seen_color_stamp: &mut Vec<u32>,
                              seen_color_first: &mut Vec<usize>| {
        if c >= forbidden_stamp.len() {
            let new_len = (c + 1).max(forbidden_stamp.len() * 2);
            forbidden_stamp.resize(new_len, 0);
            seen_color_stamp.resize(new_len, 0);
            seen_color_first.resize(new_len, UNCOLORED);
        }
    };

    for &v in &order {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            forbidden_stamp.fill(0);
            seen_color_stamp.fill(0);
            stamp = 1;
        }

        // Collect forbidden colors for `v`:
        // 1. Distance-1: c(w) for colored w in N(v).
        // 2. Case A: every k in hub_forbidden[w].
        // 3. Case B: whenever >= 2 colored neighbors u, w in N(v) share c_w, forbid all keys
        //    in nbr_colors[u] and nbr_colors[w].
        for &w in pattern.neighbors(v) {
            let cw = colors[w];
            if cw == UNCOLORED {
                continue;
            }
            ensure_color_slots(
                cw,
                &mut forbidden_stamp,
                &mut seen_color_stamp,
                &mut seen_color_first,
            );
            forbidden_stamp[cw] = stamp;

            for &k in &hub_forbidden[w] {
                ensure_color_slots(
                    k,
                    &mut forbidden_stamp,
                    &mut seen_color_stamp,
                    &mut seen_color_first,
                );
                forbidden_stamp[k] = stamp;
            }

            if seen_color_stamp[cw] != stamp {
                seen_color_stamp[cw] = stamp;
                seen_color_first[cw] = w;
            } else {
                let first_w = seen_color_first[cw];
                if first_w != UNCOLORED {
                    for &(k, _, _) in &nbr_colors[first_w] {
                        ensure_color_slots(
                            k,
                            &mut forbidden_stamp,
                            &mut seen_color_stamp,
                            &mut seen_color_first,
                        );
                        forbidden_stamp[k] = stamp;
                    }
                    seen_color_first[cw] = UNCOLORED;
                }
                for &(k, _, _) in &nbr_colors[w] {
                    ensure_color_slots(
                        k,
                        &mut forbidden_stamp,
                        &mut seen_color_stamp,
                        &mut seen_color_first,
                    );
                    forbidden_stamp[k] = stamp;
                }
            }
        }

        let mut chosen = 0usize;
        while chosen < forbidden_stamp.len() && forbidden_stamp[chosen] == stamp {
            chosen += 1;
        }
        colors[v] = chosen;
        if chosen >= n_colors {
            n_colors = chosen + 1;
            ensure_color_slots(
                chosen,
                &mut forbidden_stamp,
                &mut seen_color_stamp,
                &mut seen_color_first,
            );
        }

        // Update neighbor-color counts on `v` and its colored neighbors, and maintain `hub_forbidden`.
        for &w in pattern.neighbors(v) {
            let cw = colors[w];
            if cw == UNCOLORED {
                continue;
            }
            increment_nbr_color(&mut nbr_colors[v], cw, w);
        }

        // Event 1 (x = v): if `v` has >= 2 colored neighbors of some color `c0`, then for every
        // colored neighbor `w in N(v)` with `c(w) == c0`, `chosen` is now Case-A forbidden for `w`.
        for &(c0, count, _) in &nbr_colors[v] {
            if count >= 2 {
                for &w in pattern.neighbors(v) {
                    if colors[w] == c0 {
                        push_unique(&mut hub_forbidden[w], chosen);
                    }
                }
            }
        }

        // Event 2 (y = v): `v` adds color `chosen` to each colored neighbor `x in N(v)`.
        for &x in pattern.neighbors(v) {
            let cx = colors[x];
            if cx == UNCOLORED {
                continue;
            }
            let (new_count, first_nbr) = increment_nbr_color(&mut nbr_colors[x], chosen, v);
            if new_count == 2 {
                push_unique(&mut hub_forbidden[first_nbr], cx);
                push_unique(&mut hub_forbidden[v], cx);
            } else if new_count > 2 {
                push_unique(&mut hub_forbidden[v], cx);
            }
        }
    }

    let mut color_vertices: Vec<Vec<usize>> = vec![Vec::new(); n_colors];
    for (u, &c) in colors.iter().enumerate() {
        color_vertices[c].push(u);
    }

    let mut color_recoveries: Vec<Vec<DirectRecoveryEntry>> = vec![Vec::new(); n_colors];
    let col_ptr = pattern.lower_col_ptr();
    let row_idx = pattern.lower_row_idx();

    for col in 0..n {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        for (offset, &row) in row_idx[start..end].iter().enumerate() {
            let csc_pos = start + offset;
            if row == col {
                let c = colors[col];
                color_recoveries[c].push(DirectRecoveryEntry {
                    csc_pos,
                    row,
                    col,
                    read_row: col,
                });
            } else {
                // Edge {col, row} with col < row:
                // Prefer isolating `row` in row `col` (canonical i < j convention),
                // falling back to isolating `col` in row `row`.
                let c_row = colors[row];
                let c_col = colors[col];
                if nbr_color_count(&nbr_colors[col], c_row) == 1 {
                    color_recoveries[c_row].push(DirectRecoveryEntry {
                        csc_pos,
                        row,
                        col,
                        read_row: col,
                    });
                } else if nbr_color_count(&nbr_colors[row], c_col) == 1 {
                    color_recoveries[c_col].push(DirectRecoveryEntry {
                        csc_pos,
                        row,
                        col,
                        read_row: row,
                    });
                } else {
                    return Err(SoError::NumericalInstability(format!(
                        "powell_toint_star_coloring: edge ({col}, {row}) is not isolated in either endpoint"
                    )));
                }
            }
        }
    }

    Ok(SymmetricStarColoring {
        dim: n,
        n_colors,
        colors,
        color_vertices,
        color_recoveries,
        lower_nnz: pattern.lower_nnz(),
    })
}

#[inline]
fn increment_nbr_color(
    entries: &mut Vec<(usize, u32, usize)>,
    color: usize,
    nbr: usize,
) -> (u32, usize) {
    for entry in entries.iter_mut() {
        if entry.0 == color {
            entry.1 = entry.1.saturating_add(1);
            return (entry.1, entry.2);
        }
    }
    entries.push((color, 1, nbr));
    (1, nbr)
}

#[inline]
fn nbr_color_count(entries: &[(usize, u32, usize)], color: usize) -> u32 {
    for &(c, count, _) in entries {
        if c == color {
            return count;
        }
    }
    0
}

#[inline]
fn push_unique(list: &mut Vec<usize>, val: usize) {
    if !list.contains(&val) {
        list.push(val);
    }
}

fn emit_self_clique(
    set: &DepSet,
    dim: usize,
    scratch: &mut Vec<usize>,
    lower_off: &mut [Vec<usize>],
) {
    match set {
        DepSet::Empty => {}
        DepSet::Small(s) => {
            let sl = s.as_slice();
            if sl.len() <= 1 {
                return;
            }
            for i in 0..sl.len() {
                let u = sl[i] as usize;
                for &v_u32 in &sl[(i + 1)..] {
                    lower_off[u].push(v_u32 as usize);
                }
            }
        }
        DepSet::Bloom(_) => {
            set.collect_indices(dim, scratch);
            for i in 0..scratch.len() {
                let u = scratch[i];
                for &v in &scratch[(i + 1)..] {
                    lower_off[u].push(v);
                }
            }
        }
    }
}

fn emit_cross_pairs(
    a: &DepSet,
    b: &DepSet,
    dim: usize,
    scratch_a: &mut Vec<usize>,
    scratch_b: &mut Vec<usize>,
    lower_off: &mut [Vec<usize>],
) {
    if a.is_empty() || b.is_empty() {
        return;
    }
    a.collect_indices(dim, scratch_a);
    b.collect_indices(dim, scratch_b);
    for &u in scratch_a.iter() {
        for &v in scratch_b.iter() {
            if u != v {
                let lo = u.min(v);
                let hi = u.max(v);
                lower_off[lo].push(hi);
            }
        }
    }
}

impl CompiledGraph {
    /// Detect the exact structural Hessian sparsity pattern $\mathcal{P}(H_{uu})$ on a
    /// parameter `subspace` using two-pass reverse-marked hybrid `SmallIdxSet` ($\le 64$) /
    /// Hovland (2024) 512-bit 3-hash SplitMix64 Bloom-filter propagation.
    ///
    /// Enforces exact local $\nabla^2 \phi_v$ rules with **zero false negatives** and avoids
    /// false dense cliques on top-level linear `Sum` nodes or bilinear `Mul` nodes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any index in `subspace` is out of range or
    /// duplicated.
    pub fn hessian_sparsity_subspace(&self, subspace: &[usize]) -> SoResult<SparseHessianPattern> {
        let n_params = self.n_params();
        let d_u = subspace.len();
        let mut param_to_local: Vec<Option<usize>> = vec![None; n_params];
        for (local, &p_idx) in subspace.iter().enumerate() {
            if p_idx >= n_params {
                return Err(SoError::InvalidInput(format!(
                    "hessian_sparsity_subspace: parameter index {p_idx} out of range (n_params={n_params})"
                )));
            }
            if param_to_local[p_idx].is_some() {
                return Err(SoError::InvalidInput(format!(
                    "hessian_sparsity_subspace: duplicate parameter index {p_idx}"
                )));
            }
            param_to_local[p_idx] = Some(local);
        }
        if d_u == 0 {
            return Ok(SparseHessianPattern::from_lower_off_adj(0, Vec::new()));
        }

        let n_nodes = self.nodes.len();

        // Pass 0 (Forward O(|G|)): track whether each node depends on at least one subspace variable.
        let mut has_sub = vec![false; n_nodes];
        for (idx, &op) in self.nodes.iter().enumerate() {
            has_sub[idx] = match op {
                CompiledOp::Param(p) => param_to_local[p].is_some(),
                CompiledOp::Const(_) | CompiledOp::DataSlot(_) => false,
                CompiledOp::Neg(a)
                | CompiledOp::Square(a)
                | CompiledOp::Sqrt(a)
                | CompiledOp::Exp(a)
                | CompiledOp::Ln(a)
                | CompiledOp::Ln1p(a)
                | CompiledOp::Sin(a)
                | CompiledOp::Cos(a)
                | CompiledOp::Tanh(a)
                | CompiledOp::Abs(a)
                | CompiledOp::Softplus(a)
                | CompiledOp::Expit(a)
                | CompiledOp::Logit(a)
                | CompiledOp::Lgamma(a)
                | CompiledOp::LogNdtr(a)
                | CompiledOp::LogNormSf(a) => has_sub[a],
                CompiledOp::PowConst(a, p) => p != 0.0 && has_sub[a],
                CompiledOp::Add(a, b)
                | CompiledOp::Sub(a, b)
                | CompiledOp::Mul(a, b)
                | CompiledOp::Div(a, b)
                | CompiledOp::Pow(a, b)
                | CompiledOp::NormalLogpdfSum {
                    mu: a, sigma: b, ..
                } => has_sub[a] || has_sub[b],
                CompiledOp::Sum { var_start, len }
                | CompiledOp::LogSumExp { var_start, len }
                | CompiledOp::LinearCombination { var_start, len, .. } => self.var_pool
                    [var_start..var_start + len]
                    .iter()
                    .any(|&c| has_sub[c]),
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    self.var_pool[lhs_start..lhs_start + len]
                        .iter()
                        .any(|&c| has_sub[c])
                        || self.var_pool[rhs_start..rhs_start + len]
                            .iter()
                            .any(|&c| has_sub[c])
                }
                CompiledOp::QuadFormInvChol {
                    diff_start, dim, ..
                } => self.var_pool[diff_start..diff_start + dim]
                    .iter()
                    .any(|&c| has_sub[c]),
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = crate::lower_tri_len(dim);
                    self.var_pool[lower_start..lower_start + packed]
                        .iter()
                        .any(|&c| has_sub[c])
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = crate::lower_tri_len(dim);
                    self.var_pool[lower_start..lower_start + packed]
                        .iter()
                        .any(|&c| has_sub[c])
                        || self.var_pool[diff_start..diff_start + dim]
                            .iter()
                            .any(|&c| has_sub[c])
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    n_feat,
                    ..
                } => {
                    has_sub[sigma]
                        || self.var_pool[beta_start..beta_start + n_feat]
                            .iter()
                            .any(|&c| has_sub[c])
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start, n_feat, ..
                } => self.var_pool[beta_start..beta_start + n_feat]
                    .iter()
                    .any(|&c| has_sub[c]),
                CompiledOp::OdeRk45Solve {
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                    ..
                } => {
                    self.var_pool[y0_start..y0_start + state_dim]
                        .iter()
                        .any(|&c| has_sub[c])
                        || self.var_pool[theta_start..theta_start + param_dim]
                            .iter()
                            .any(|&c| has_sub[c])
                }
                CompiledOp::OdeRk45Extract { solve_node, .. } => has_sub[solve_node],
            };
        }

        // Pass 1 (Reverse O(|G|)): mark live nodes and mark `needs_dep` ONLY for arguments of
        // live nonlinear operations (and their subspace-dependent ancestors).
        let mut live = vec![false; n_nodes];
        let mut needs_dep = vec![false; n_nodes];
        live[self.output_node] = true;

        for idx in (0..n_nodes).rev() {
            if !live[idx] {
                continue;
            }
            let prop = needs_dep[idx];
            match self.nodes[idx] {
                CompiledOp::Param(_) | CompiledOp::Const(_) | CompiledOp::DataSlot(_) => {}
                // Linear unary ops: never generate local second partials.
                CompiledOp::Neg(a) => {
                    live[a] = true;
                    if prop && has_sub[a] {
                        needs_dep[a] = true;
                    }
                }
                CompiledOp::PowConst(a, 0.0 | 1.0) => {
                    live[a] = true;
                    if prop && matches!(self.nodes[idx], CompiledOp::PowConst(_, 1.0)) && has_sub[a]
                    {
                        needs_dep[a] = true;
                    }
                }
                // Nonlinear unary ops: need D[a] for D[a] x D[a].
                CompiledOp::Square(a)
                | CompiledOp::Sqrt(a)
                | CompiledOp::Exp(a)
                | CompiledOp::Ln(a)
                | CompiledOp::Ln1p(a)
                | CompiledOp::PowConst(a, _)
                | CompiledOp::Sin(a)
                | CompiledOp::Cos(a)
                | CompiledOp::Tanh(a)
                | CompiledOp::Abs(a)
                | CompiledOp::Softplus(a)
                | CompiledOp::Expit(a)
                | CompiledOp::Logit(a)
                | CompiledOp::Lgamma(a)
                | CompiledOp::LogNdtr(a)
                | CompiledOp::LogNormSf(a) => {
                    live[a] = true;
                    if has_sub[a] {
                        needs_dep[a] = true;
                    }
                }
                // Linear binary ops.
                CompiledOp::Add(a, b) | CompiledOp::Sub(a, b) => {
                    live[a] = true;
                    live[b] = true;
                    if prop {
                        if has_sub[a] {
                            needs_dep[a] = true;
                        }
                        if has_sub[b] {
                            needs_dep[b] = true;
                        }
                    }
                }
                // Bilinear Mul: needs D[a] and D[b] only if BOTH depend on subspace (or `prop`).
                CompiledOp::Mul(a, b) => {
                    live[a] = true;
                    live[b] = true;
                    if (has_sub[a] && has_sub[b]) || (prop && has_sub[a]) {
                        needs_dep[a] = true;
                    }
                    if (has_sub[a] && has_sub[b]) || (prop && has_sub[b]) {
                        needs_dep[b] = true;
                    }
                }
                // Div(a, b): nonlinear in b (b x b) and cross (a x b); linear in a alone!
                CompiledOp::Div(a, b) => {
                    live[a] = true;
                    live[b] = true;
                    if has_sub[b] {
                        needs_dep[b] = true;
                        if has_sub[a] {
                            needs_dep[a] = true;
                        }
                    } else if prop && has_sub[a] {
                        needs_dep[a] = true;
                    }
                }
                // General nonlinear binary ops.
                CompiledOp::Pow(a, b)
                | CompiledOp::NormalLogpdfSum {
                    mu: a, sigma: b, ..
                } => {
                    live[a] = true;
                    live[b] = true;
                    if has_sub[a] {
                        needs_dep[a] = true;
                    }
                    if has_sub[b] {
                        needs_dep[b] = true;
                    }
                }
                // Linear variadic ops: NEVER force needs_dep on children unless an ancestor needs it!
                CompiledOp::Sum { var_start, len }
                | CompiledOp::LinearCombination { var_start, len, .. } => {
                    for &c in &self.var_pool[var_start..var_start + len] {
                        live[c] = true;
                        if prop && has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                // Bilinear Dot: cross-pairs per term (a_k, b_k).
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        live[a] = true;
                        live[b] = true;
                        if (has_sub[a] && has_sub[b]) || (prop && has_sub[a]) {
                            needs_dep[a] = true;
                        }
                        if (has_sub[a] && has_sub[b]) || (prop && has_sub[b]) {
                            needs_dep[b] = true;
                        }
                    }
                }
                // Variadic nonlinear ops.
                CompiledOp::LogSumExp { var_start, len } => {
                    for &c in &self.var_pool[var_start..var_start + len] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::QuadFormInvChol {
                    diff_start, dim, ..
                } => {
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = crate::lower_tri_len(dim);
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = crate::lower_tri_len(dim);
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    n_feat,
                    ..
                } => {
                    live[sigma] = true;
                    if has_sub[sigma] {
                        needs_dep[sigma] = true;
                    }
                    for &c in &self.var_pool[beta_start..beta_start + n_feat] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start, n_feat, ..
                } => {
                    for &c in &self.var_pool[beta_start..beta_start + n_feat] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::OdeRk45Solve {
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                    ..
                } => {
                    for &c in &self.var_pool[y0_start..y0_start + state_dim] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                    for &c in &self.var_pool[theta_start..theta_start + param_dim] {
                        live[c] = true;
                        if has_sub[c] {
                            needs_dep[c] = true;
                        }
                    }
                }
                CompiledOp::OdeRk45Extract { solve_node, .. } => {
                    live[solve_node] = true;
                    if prop && has_sub[solve_node] {
                        needs_dep[solve_node] = true;
                    }
                }
            }
        }

        // Pass 2 (Forward): propagate DepSet ONLY on `needs_dep` nodes and emit local Hessian edges.
        let mut deps: Vec<DepSet> = vec![DepSet::Empty; n_nodes];
        let mut lower_off: Vec<Vec<usize>> = vec![Vec::new(); d_u];
        let mut scratch_a: Vec<usize> = Vec::new();
        let mut scratch_b: Vec<usize> = Vec::new();

        for idx in 0..n_nodes {
            if !live[idx] {
                continue;
            }
            let op = self.nodes[idx];

            // Emit local second-partial pairs for this live node.
            match op {
                CompiledOp::Param(_)
                | CompiledOp::Const(_)
                | CompiledOp::DataSlot(_)
                | CompiledOp::Neg(_)
                | CompiledOp::Add(_, _)
                | CompiledOp::Sub(_, _)
                | CompiledOp::Sum { .. }
                | CompiledOp::LinearCombination { .. } => {}
                CompiledOp::PowConst(_, 0.0 | 1.0) => {}
                CompiledOp::Square(a)
                | CompiledOp::Sqrt(a)
                | CompiledOp::Exp(a)
                | CompiledOp::Ln(a)
                | CompiledOp::Ln1p(a)
                | CompiledOp::PowConst(a, _)
                | CompiledOp::Sin(a)
                | CompiledOp::Cos(a)
                | CompiledOp::Tanh(a)
                | CompiledOp::Abs(a)
                | CompiledOp::Softplus(a)
                | CompiledOp::Expit(a)
                | CompiledOp::Logit(a)
                | CompiledOp::Lgamma(a)
                | CompiledOp::LogNdtr(a)
                | CompiledOp::LogNormSf(a) => {
                    emit_self_clique(&deps[a], d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::Mul(a, b) => {
                    emit_cross_pairs(
                        &deps[a],
                        &deps[b],
                        d_u,
                        &mut scratch_a,
                        &mut scratch_b,
                        &mut lower_off,
                    );
                }
                CompiledOp::Div(a, b) => {
                    emit_cross_pairs(
                        &deps[a],
                        &deps[b],
                        d_u,
                        &mut scratch_a,
                        &mut scratch_b,
                        &mut lower_off,
                    );
                    emit_self_clique(&deps[b], d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::Pow(a, b)
                | CompiledOp::NormalLogpdfSum {
                    mu: a, sigma: b, ..
                } => {
                    let mut u = deps[a].clone();
                    u.union_with(&deps[b]);
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let lhs = &self.var_pool[lhs_start..lhs_start + len];
                    let rhs = &self.var_pool[rhs_start..rhs_start + len];
                    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                        emit_cross_pairs(
                            &deps[a],
                            &deps[b],
                            d_u,
                            &mut scratch_a,
                            &mut scratch_b,
                            &mut lower_off,
                        );
                    }
                }
                CompiledOp::LogSumExp { var_start, len } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[var_start..var_start + len] {
                        u.union_with(&deps[c]);
                    }
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::QuadFormInvChol {
                    diff_start, dim, ..
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        u.union_with(&deps[c]);
                    }
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = crate::lower_tri_len(dim);
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        u.union_with(&deps[c]);
                    }
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = crate::lower_tri_len(dim);
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        u.union_with(&deps[c]);
                    }
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        u.union_with(&deps[c]);
                    }
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    x_mat_idx,
                    n_feat,
                    ..
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_data = self.prevalidated_mats[x_mat_idx].as_slice();
                    let has_sub_beta: Vec<usize> = beta_vars
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &b_idx)| (!deps[b_idx].is_empty()).then_some(j))
                        .collect();
                    emit_self_clique(&deps[sigma], d_u, &mut scratch_a, &mut lower_off);
                    if !has_sub_beta.is_empty() {
                        for row in x_data.chunks_exact(n_feat) {
                            let mut s_i = DepSet::Empty;
                            for &j in &has_sub_beta {
                                if row[j] != 0.0 {
                                    s_i.union_with(&deps[beta_vars[j]]);
                                }
                            }
                            emit_self_clique(&s_i, d_u, &mut scratch_a, &mut lower_off);
                            emit_cross_pairs(
                                &s_i,
                                &deps[sigma],
                                d_u,
                                &mut scratch_a,
                                &mut scratch_b,
                                &mut lower_off,
                            );
                        }
                    }
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start,
                    x_mat_idx,
                    n_feat,
                    ..
                } => {
                    let beta_vars = &self.var_pool[beta_start..beta_start + n_feat];
                    let x_data = self.prevalidated_mats[x_mat_idx].as_slice();
                    let has_sub_beta: Vec<usize> = beta_vars
                        .iter()
                        .enumerate()
                        .filter_map(|(j, &b_idx)| (!deps[b_idx].is_empty()).then_some(j))
                        .collect();
                    if !has_sub_beta.is_empty() {
                        for row in x_data.chunks_exact(n_feat) {
                            let mut s_i = DepSet::Empty;
                            for &j in &has_sub_beta {
                                if row[j] != 0.0 {
                                    s_i.union_with(&deps[beta_vars[j]]);
                                }
                            }
                            emit_self_clique(&s_i, d_u, &mut scratch_a, &mut lower_off);
                        }
                    }
                }
                CompiledOp::OdeRk45Solve {
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                    ..
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[y0_start..y0_start + state_dim] {
                        u.union_with(&deps[c]);
                    }
                    for &c in &self.var_pool[theta_start..theta_start + param_dim] {
                        u.union_with(&deps[c]);
                    }
                    emit_self_clique(&u, d_u, &mut scratch_a, &mut lower_off);
                }
                CompiledOp::OdeRk45Extract { .. } => {}
            }

            // Propagate dependency set ONLY if a downstream nonlinear consumer needs it.
            if !needs_dep[idx] {
                continue;
            }
            let out_dep = match op {
                CompiledOp::Param(p) => match param_to_local[p] {
                    Some(local) => DepSet::Small(SmallIdxSet::singleton(local as u32)),
                    None => DepSet::Empty,
                },
                CompiledOp::Const(_) | CompiledOp::DataSlot(_) => DepSet::Empty,
                CompiledOp::PowConst(_, 0.0) => DepSet::Empty,
                CompiledOp::Neg(a)
                | CompiledOp::Square(a)
                | CompiledOp::Sqrt(a)
                | CompiledOp::Exp(a)
                | CompiledOp::Ln(a)
                | CompiledOp::Ln1p(a)
                | CompiledOp::PowConst(a, _)
                | CompiledOp::Sin(a)
                | CompiledOp::Cos(a)
                | CompiledOp::Tanh(a)
                | CompiledOp::Abs(a)
                | CompiledOp::Softplus(a)
                | CompiledOp::Expit(a)
                | CompiledOp::Logit(a)
                | CompiledOp::Lgamma(a)
                | CompiledOp::LogNdtr(a)
                | CompiledOp::LogNormSf(a) => deps[a].clone(),
                CompiledOp::Add(a, b)
                | CompiledOp::Sub(a, b)
                | CompiledOp::Mul(a, b)
                | CompiledOp::Div(a, b)
                | CompiledOp::Pow(a, b)
                | CompiledOp::NormalLogpdfSum {
                    mu: a, sigma: b, ..
                } => {
                    let mut u = deps[a].clone();
                    u.union_with(&deps[b]);
                    u
                }
                CompiledOp::Sum { var_start, len }
                | CompiledOp::LogSumExp { var_start, len }
                | CompiledOp::LinearCombination { var_start, len, .. } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[var_start..var_start + len] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::Dot {
                    lhs_start,
                    rhs_start,
                    len,
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[lhs_start..lhs_start + len] {
                        u.union_with(&deps[c]);
                    }
                    for &c in &self.var_pool[rhs_start..rhs_start + len] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::QuadFormInvChol {
                    diff_start, dim, ..
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::SymCholeskyLogDet { lower_start, dim } => {
                    let packed = crate::lower_tri_len(dim);
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::SymCholeskyQuadForm {
                    lower_start,
                    diff_start,
                    dim,
                } => {
                    let packed = crate::lower_tri_len(dim);
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[lower_start..lower_start + packed] {
                        u.union_with(&deps[c]);
                    }
                    for &c in &self.var_pool[diff_start..diff_start + dim] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::LinearNormalLogpdfSum {
                    beta_start,
                    sigma,
                    n_feat,
                    ..
                } => {
                    let mut u = deps[sigma].clone();
                    for &c in &self.var_pool[beta_start..beta_start + n_feat] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::LinearBernoulliLogitLogpmfSum {
                    beta_start, n_feat, ..
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[beta_start..beta_start + n_feat] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::OdeRk45Solve {
                    y0_start,
                    theta_start,
                    state_dim,
                    param_dim,
                    ..
                } => {
                    let mut u = DepSet::Empty;
                    for &c in &self.var_pool[y0_start..y0_start + state_dim] {
                        u.union_with(&deps[c]);
                    }
                    for &c in &self.var_pool[theta_start..theta_start + param_dim] {
                        u.union_with(&deps[c]);
                    }
                    u
                }
                CompiledOp::OdeRk45Extract { solve_node, .. } => deps[solve_node].clone(),
            };
            deps[idx] = out_dep;
        }

        Ok(SparseHessianPattern::from_lower_off_adj(d_u, lower_off))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;

    fn verify_star_coloring(pattern: &SparseHessianPattern, coloring: &SymmetricStarColoring) {
        let n = pattern.dim();
        let colors = coloring.colors();
        assert_eq!(colors.len(), n);
        // 1. Proper distance-1 coloring.
        for u in 0..n {
            assert!(colors[u] < coloring.n_colors());
            for &v in pattern.neighbors(u) {
                assert_ne!(
                    colors[u], colors[v],
                    "distance-1 violation on edge ({u}, {v})"
                );
            }
        }
        // 2. Every edge is directly isolated in its assigned `read_row` under its assigned color.
        let mut covered = vec![false; pattern.lower_nnz()];
        for q in 0..coloring.n_colors() {
            for e in coloring.recoveries_of_color(q) {
                assert!(!covered[e.csc_pos], "duplicate csc_pos {}", e.csc_pos);
                covered[e.csc_pos] = true;
                if e.row == e.col {
                    assert_eq!(e.read_row, e.col);
                    assert_eq!(colors[e.col], q);
                } else {
                    let other = if e.read_row == e.row { e.col } else { e.row };
                    assert_eq!(colors[other], q);
                    let count = pattern
                        .neighbors(e.read_row)
                        .iter()
                        .filter(|&&nbr| colors[nbr] == q)
                        .count();
                    assert_eq!(
                        count, 1,
                        "edge ({}, {}) not isolated in read_row {} for color {q}",
                        e.row, e.col, e.read_row
                    );
                }
            }
        }
        assert!(covered.iter().all(|&c| c), "all lower_nnz must be covered");
    }

    #[test]
    fn powell_toint_chromatic_numbers_on_canonical_graphs() {
        // 1. Random-effects `(1 + x1 + x2 | g)`: 500 groups of disjoint K_3 cliques -> C = 3.
        let q = 3;
        let g = 500;
        let mut re_edges = Vec::new();
        for grp in 0..g {
            let base = grp * q;
            for i in 0..q {
                for j in (i + 1)..q {
                    re_edges.push((base + i, base + j));
                }
            }
        }
        let re_pat = SparseHessianPattern::from_symmetric_edges(g * q, &re_edges).unwrap();
        let re_col = powell_toint_star_coloring(&re_pat).unwrap();
        verify_star_coloring(&re_pat, &re_col);
        assert_eq!(re_col.n_colors(), q);

        // 2. Arrowhead (1 hub + 10_000 leaves) -> C = 2!
        let n_leaves = 10_000;
        let arrow_edges: Vec<(usize, usize)> = (1..=n_leaves).map(|leaf| (0, leaf)).collect();
        let arrow_pat =
            SparseHessianPattern::from_symmetric_edges(n_leaves + 1, &arrow_edges).unwrap();
        let arrow_col = powell_toint_star_coloring(&arrow_pat).unwrap();
        verify_star_coloring(&arrow_pat, &arrow_col);
        assert_eq!(arrow_col.n_colors(), 2);

        // 3. AR(1) tridiagonal path of length 2000 -> C = 3!
        let n_ar = 2_000;
        let ar_edges: Vec<(usize, usize)> = (0..(n_ar - 1)).map(|i| (i, i + 1)).collect();
        let ar_pat = SparseHessianPattern::from_symmetric_edges(n_ar, &ar_edges).unwrap();
        let ar_col = powell_toint_star_coloring(&ar_pat).unwrap();
        verify_star_coloring(&ar_pat, &ar_col);
        assert_eq!(ar_col.n_colors(), 3);

        // 4. 2D 5-point spatial grid (20 x 20) -> C <= 6 (specifically C = 6 or 5).
        let side = 20;
        let mut grid_edges = Vec::new();
        for r in 0..side {
            for c in 0..side {
                let u = r * side + c;
                if c + 1 < side {
                    grid_edges.push((u, u + 1));
                }
                if r + 1 < side {
                    grid_edges.push((u, u + side));
                }
            }
        }
        let grid_pat =
            SparseHessianPattern::from_symmetric_edges(side * side, &grid_edges).unwrap();
        let grid_col = powell_toint_star_coloring(&grid_pat).unwrap();
        verify_star_coloring(&grid_pat, &grid_col);
        assert!(
            grid_col.n_colors() <= 6,
            "expected C <= 6 on 2D 5-pt grid, got {}",
            grid_col.n_colors()
        );
    }

    #[test]
    fn reverse_marked_sparsity_avoids_false_cliques_on_sum_and_bilinear_mul() {
        // Model: theta * sum_i u_i + sum_i (u_i^2 + (u_{i+1} - rho u_i)^2)
        // Top-level Sum and theta * sum_i u_i must NOT create a dense clique over u!
        let d_u = 100;
        let mut gb = GraphBuilder::new();
        let theta = gb.param("theta");
        let rho = gb.param("rho");
        let u = gb.params("u", d_u);

        let sum_u = gb.sum(&u);
        let bilinear = gb.mul(theta, sum_u);

        let mut terms = vec![bilinear];
        for i in 0..d_u {
            let ui_sq = gb.square(u[i]);
            terms.push(ui_sq);
            if i + 1 < d_u {
                let r_ui = gb.mul(rho, u[i]);
                let diff = gb.sub(u[i + 1], r_ui);
                let diff_sq = gb.square(diff);
                terms.push(diff_sq);
            }
        }
        let out = gb.sum(&terms);
        let graph = gb.compile(out).unwrap();
        let latent_idx: Vec<usize> = (2..(2 + d_u)).collect();

        let pat = graph.hessian_sparsity_subspace(&latent_idx).unwrap();
        // Exact tridiagonal: d_u - 1 off-diagonal edges!
        assert_eq!(pat.n_off_diag_edges(), d_u - 1);
        let col = powell_toint_star_coloring(&pat).unwrap();
        verify_star_coloring(&pat, &col);
        assert_eq!(col.n_colors(), 3);
    }

    #[test]
    fn bloom_promotion_has_zero_false_negatives_for_wide_nonlinear_node() {
        // Wide nonlinear node with 80 inputs (> 64 SmallIdxSet threshold) triggers Bloom promotion.
        let d_u = 80;
        let mut gb = GraphBuilder::new();
        let u = gb.params("u", d_u);
        let s = gb.sum(&u);
        let out = gb.exp(s);
        let graph = gb.compile(out).unwrap();
        let latent_idx: Vec<usize> = (0..d_u).collect();

        let pat = graph.hessian_sparsity_subspace(&latent_idx).unwrap();
        // Every pair (i, j) with i < j must be present (zero false negatives).
        assert_eq!(pat.n_off_diag_edges(), d_u * (d_u - 1) / 2);
    }

    #[test]
    fn colored_lower_hessian_assembly_matches_dense_eval_hessian_exactly() {
        // Non-trivial sparse graph combining arrowhead hub + AR(1) chain + nonlinear links.
        let mut gb = GraphBuilder::new();
        let theta = gb.param("theta");
        let u = gb.params("u", 8);
        let mut terms = Vec::new();
        for i in 1..8 {
            // Arrowhead hub coupling with u[0]
            let s = gb.add(u[0], u[i]);
            let sp = gb.softplus(s);
            terms.push(sp);
            // Chain coupling with previous
            if i >= 2 {
                let d = gb.sub(u[i], u[i - 1]);
                let d_sq = gb.square(d);
                terms.push(gb.mul(theta, d_sq));
            }
        }
        let out = gb.sum(&terms);
        let graph = gb.compile(out).unwrap();
        let latent_idx: Vec<usize> = (1..9).collect();

        let pat = graph.hessian_sparsity_subspace(&latent_idx).unwrap();
        let col = powell_toint_star_coloring(&pat).unwrap();
        verify_star_coloring(&pat, &col);

        let pt = [1.3, 0.2, -0.5, 0.7, -0.1, 0.4, -0.8, 0.6, -0.3];
        let mut ws = graph.new_workspace();
        let (_, _, dense_h) = graph.eval_hessian(&pt, &mut ws).unwrap();

        let mut tangent_buf = vec![0.0_f64; graph.n_params()];
        let mut lower_vals = vec![0.0_f64; pat.lower_nnz()];
        col.eval_lower_hessian_values_into(
            &graph,
            &pt,
            &latent_idx,
            false,
            &mut ws,
            &mut tangent_buf,
            &mut lower_vals,
        )
        .unwrap();

        // Check every lower-triangle entry in the full 8x8 subspace matches dense_h!
        let col_ptr = pat.lower_col_ptr();
        let row_idx = pat.lower_row_idx();
        for c in 0..8 {
            let rows = &row_idx[col_ptr[c]..col_ptr[c + 1]];
            let vals = &lower_vals[col_ptr[c]..col_ptr[c + 1]];
            for r in c..8 {
                let expected = dense_h[(latent_idx[r], latent_idx[c])];
                let got = match rows.binary_search(&r) {
                    Ok(pos) => vals[pos],
                    Err(_) => 0.0,
                };
                assert!(
                    (got - expected).abs() < 1e-13,
                    "Hessian mismatch at ({r}, {c}): got={got}, expected={expected}"
                );
            }
        }
    }
}
