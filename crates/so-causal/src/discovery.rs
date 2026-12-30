//! Causal Discovery algorithms, conditional independence tests, Reisach et al. (2021)
//! varsortability diagnostics, and structural graph evaluation metrics (Wave C3):
//!
//! - [`CiTest`]: `FisherZ`, `Gsq`, `Kci` (exact $O(n^2)$ Hadamard null), and `Rcit`
//!   (Strobl et al. 2019 Random Fourier Features).
//! - [`PcAlgorithm`]: Order-independent Stable-PC with Meek R1–R4 closure $\to$ [`Cpdag`].
//! - [`FciAlgorithm`]: Possible-D-Sep pruning + Zhang (2008) R0–R10 orientation rules $\to$ [`Pag`].
//! - [`GesAlgorithm`]: Chickering (2002) forward/backward greedy equivalence search with
//!   Gaussian BIC or discrete BDeu scoring + Dor–Tarsi `pdag2dag` / Chickering `dag2cpdag`.
//! - [`DirectLingam`]: Shimizu et al. (2011) + Hyvärinen–Smith (2013) `pwling` causal
//!   ordering with BIC-selected Adaptive Lasso (`so_optim::solve_elastic_net_path`).
//! - [`Dagma`]: Bello et al. (2022) log-det acyclicity central-path solver with exact
//!   Kotelyanskiĭ unpivoted-LU $M$-matrix domain checks and off-diagonal L-BFGS-B optimization.
//! - [`varsortability`], [`structural_hamming_distance`], [`skeleton_f1`], [`orientation_f1`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};
use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_linalg::{
    CholeskySolver, ColPivQrSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec,
    mat_mul, mat_mul_t, symmetrize, validate_finite_mat,
};
use so_optim::{
    Bounds, CoordinateDescentConfig, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective,
    compute_lambda_max, log_lambda_grid, minimize_lbfgs_b, solve_elastic_net_path,
};
use so_special::{erfc, gammaincc, lgamma};

use crate::scm::CausalGraph;
use crate::utils::validate_alpha;

// ============================================================================
// 1. Graph Representations (Endpoint, Cpdag, Pag, DiscoveryGraph, DiscoveryResult)
// ============================================================================

/// Edge endpoint mark at a target node $v$ along edge $\{u, v\}$ in a DAG, CPDAG, or PAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Endpoint {
    /// No edge present.
    #[default]
    None,
    /// Tail mark (`-`).
    Tail,
    /// Arrowhead mark (`>`).
    Arrow,
    /// Circle mark (`o`, uncertain orientation in a PAG).
    Circle,
}

/// Completed Partially Directed Acyclic Graph (CPDAG) representing a Markov equivalence class
/// of DAGs.
///
/// Convention: `adj[i][j]` stores the endpoint mark AT node `j` on edge `{i, j}`:
/// - `i -> j`: `adj[i][j] == Arrow` and `adj[j][i] == Tail`
/// - `i - j`: `adj[i][j] == Tail` and `adj[j][i] == Tail`
/// - non-adjacent: `adj[i][j] == None` and `adj[j][i] == None`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Cpdag {
    /// Ordered variable names (length $d$).
    pub nodes: Vec<String>,
    /// $d \times d$ endpoint matrix where `adj[i][j]` is the mark at `j` on edge `{i, j}`.
    pub adj: Vec<Vec<Endpoint>>,
}

impl Cpdag {
    /// Create an empty graph with `nodes`.
    #[must_use]
    pub fn new(nodes: Vec<String>) -> Self {
        let d = nodes.len();
        Self {
            nodes,
            adj: vec![vec![Endpoint::None; d]; d],
        }
    }

    /// Construct a fully directed DAG [`Cpdag`] from node count `d` and directed edges `(u, v)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on out-of-range indices or self-loops.
    pub fn from_directed_edges(nodes: Vec<String>, edges: &[(usize, usize)]) -> SoResult<Self> {
        let d = nodes.len();
        let mut g = Self::new(nodes);
        for &(u, v) in edges {
            if u >= d || v >= d || u == v {
                return Err(SoError::InvalidInput(format!(
                    "Cpdag::from_directed_edges: invalid edge ({u}, {v}) for d={d}"
                )));
            }
            g.set_directed(u, v);
        }
        Ok(g)
    }

    /// Number of vertices $d$.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` iff `i` and `j` are adjacent.
    #[must_use]
    pub fn is_adjacent(&self, i: usize, j: usize) -> bool {
        self.adj[i][j] != Endpoint::None
    }

    /// Return `true` iff `i -> j` is strictly directed.
    #[must_use]
    pub fn is_directed(&self, i: usize, j: usize) -> bool {
        self.adj[i][j] == Endpoint::Arrow && self.adj[j][i] == Endpoint::Tail
    }

    /// Return `true` iff `i - j` is undirected.
    #[must_use]
    pub fn is_undirected(&self, i: usize, j: usize) -> bool {
        self.adj[i][j] == Endpoint::Tail && self.adj[j][i] == Endpoint::Tail
    }

    /// Set directed edge `i -> j`.
    pub fn set_directed(&mut self, i: usize, j: usize) {
        self.adj[i][j] = Endpoint::Arrow;
        self.adj[j][i] = Endpoint::Tail;
    }

    /// Set undirected edge `i - j`.
    pub fn set_undirected(&mut self, i: usize, j: usize) {
        self.adj[i][j] = Endpoint::Tail;
        self.adj[j][i] = Endpoint::Tail;
    }

    /// Remove edge `{i, j}`.
    pub fn remove_edge(&mut self, i: usize, j: usize) {
        self.adj[i][j] = Endpoint::None;
        self.adj[j][i] = Endpoint::None;
    }

    /// List all directed edges `(u, v)` ($u \to v$).
    #[must_use]
    pub fn directed_edges(&self) -> Vec<(usize, usize)> {
        let d = self.n_nodes();
        let mut out = Vec::new();
        for i in 0..d {
            for j in 0..d {
                if self.is_directed(i, j) {
                    out.push((i, j));
                }
            }
        }
        out
    }

    /// List all undirected edges `(u, v)` with `u < v`.
    #[must_use]
    pub fn undirected_edges(&self) -> Vec<(usize, usize)> {
        let d = self.n_nodes();
        let mut out = Vec::new();
        for i in 0..d {
            for j in (i + 1)..d {
                if self.is_undirected(i, j) {
                    out.push((i, j));
                }
            }
        }
        out
    }

    /// Binary directed adjacency matrix $A_{ij} = \mathbf{1}\{i \to j\}$.
    #[must_use]
    pub fn to_directed_binary(&self) -> Vec<Vec<bool>> {
        let d = self.n_nodes();
        (0..d)
            .map(|i| (0..d).map(|j| self.is_directed(i, j)).collect())
            .collect()
    }

    /// Convert a fully directed DAG [`Cpdag`] into a [`CausalGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if undirected edges remain or cycles exist.
    pub fn to_causal_graph(&self) -> SoResult<CausalGraph> {
        if !self.undirected_edges().is_empty() {
            return Err(SoError::InvalidInput(
                "Cpdag::to_causal_graph: graph contains undirected edges (not a fully oriented DAG)"
                    .to_owned(),
            ));
        }
        let mut g = CausalGraph::new();
        for name in &self.nodes {
            g.add_node(name)?;
        }
        for (u, v) in self.directed_edges() {
            g.add_directed(&self.nodes[u], &self.nodes[v])?;
        }
        Ok(g)
    }
}

/// Partial Ancestral Graph (PAG) returned by [`FciAlgorithm`], supporting `Tail`, `Arrow`,
/// and `Circle` endpoints (including bidirected latent-confounder arcs `i <-> j`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pag {
    /// Ordered variable names (length $d$).
    pub nodes: Vec<String>,
    /// $d \times d$ endpoint matrix where `adj[i][j]` is the mark at `j` on edge `{i, j}`.
    pub adj: Vec<Vec<Endpoint>>,
}

impl Pag {
    /// Create an empty PAG with `nodes`.
    #[must_use]
    pub fn new(nodes: Vec<String>) -> Self {
        let d = nodes.len();
        Self {
            nodes,
            adj: vec![vec![Endpoint::None; d]; d],
        }
    }

    /// Number of vertices $d$.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` iff `i` and `j` are adjacent.
    #[must_use]
    pub fn is_adjacent(&self, i: usize, j: usize) -> bool {
        self.adj[i][j] != Endpoint::None
    }

    /// Endpoint mark at `to` on edge `{from, to}`.
    #[must_use]
    pub fn endpoint_at(&self, from: usize, to: usize) -> Endpoint {
        self.adj[from][to]
    }

    /// List all definitely directed edges `i -> j` (`adj[i][j] == Arrow && adj[j][i] == Tail`).
    #[must_use]
    pub fn directed_edges(&self) -> Vec<(usize, usize)> {
        let d = self.n_nodes();
        let mut out = Vec::new();
        for i in 0..d {
            for j in 0..d {
                if self.adj[i][j] == Endpoint::Arrow && self.adj[j][i] == Endpoint::Tail {
                    out.push((i, j));
                }
            }
        }
        out
    }

    /// List all bidirected edges `i <-> j` with `i < j`.
    #[must_use]
    pub fn bidirected_edges(&self) -> Vec<(usize, usize)> {
        let d = self.n_nodes();
        let mut out = Vec::new();
        for i in 0..d {
            for j in (i + 1)..d {
                if self.adj[i][j] == Endpoint::Arrow && self.adj[j][i] == Endpoint::Arrow {
                    out.push((i, j));
                }
            }
        }
        out
    }

    /// Binary definite-directed adjacency matrix $A_{ij} = \mathbf{1}\{i \to j\}$.
    #[must_use]
    pub fn to_directed_binary(&self) -> Vec<Vec<bool>> {
        let d = self.n_nodes();
        (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| self.adj[i][j] == Endpoint::Arrow && self.adj[j][i] == Endpoint::Tail)
                    .collect()
            })
            .collect()
    }
}

/// Polymorphic discovered causal graph across DAG, CPDAG, and PAG outputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscoveryGraph {
    /// Fully oriented DAG (e.g. from [`DirectLingam`] or [`Dagma`]).
    Dag(Cpdag),
    /// Markov equivalence class CPDAG (e.g. from [`PcAlgorithm`] or [`GesAlgorithm`]).
    Cpdag(Cpdag),
    /// Partial Ancestral Graph PAG (from [`FciAlgorithm`]).
    Pag(Pag),
}

impl DiscoveryGraph {
    /// Number of nodes $d$.
    #[must_use]
    pub fn n_nodes(&self) -> usize {
        match self {
            Self::Dag(g) | Self::Cpdag(g) => g.n_nodes(),
            Self::Pag(p) => p.n_nodes(),
        }
    }

    /// Borrow underlying endpoint matrix `adj[i][j]`.
    #[must_use]
    pub fn endpoints(&self) -> &[Vec<Endpoint>] {
        match self {
            Self::Dag(g) | Self::Cpdag(g) => &g.adj,
            Self::Pag(p) => &p.adj,
        }
    }

    /// Binary directed adjacency matrix $A_{ij} = \mathbf{1}\{i \to j\}$.
    #[must_use]
    pub fn to_directed_binary(&self) -> Vec<Vec<bool>> {
        match self {
            Self::Dag(g) | Self::Cpdag(g) => g.to_directed_binary(),
            Self::Pag(p) => p.to_directed_binary(),
        }
    }
}

/// Unified output of all Wave C3 causal discovery algorithms, carrying the mandatory
/// Reisach et al. (2021) [`varsortability`] diagnostic and `standardize_inputs` flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscoveryResult {
    /// Discovery algorithm name (`"pc"`, `"fci"`, `"ges"`, `"direct_lingam"`, `"dagma"`).
    pub algorithm: String,
    /// Discovered graph (DAG, CPDAG, or PAG).
    pub graph: DiscoveryGraph,
    /// Optional weighted adjacency matrix $W \in \mathbb{R}^{d \times d}$ ($W_{ij}$ for $i \to j$).
    #[serde(default, with = "serde_opt_mat")]
    pub weights: Option<Mat<f64>>,
    /// Optional causal topological ordering (populated by [`DirectLingam`]).
    pub causal_order: Option<Vec<usize>>,
    /// Reisach et al. (2021) varsortability diagnostic in `[0, 1]` (`0.5` under standardization or empty paths).
    pub varsortability: f64,
    /// Whether inputs were standardized to unit variance before running discovery.
    pub standardize_inputs: bool,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Variable count $d$.
    pub n_vars: usize,
    /// Number of conditional independence tests executed (`0` for score/continuous methods).
    pub n_ci_tests: usize,
    /// Optional terminal objective / BIC score (`GesAlgorithm` or `Dagma`).
    pub score: Option<f64>,
}

mod serde_opt_mat {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub(super) fn serialize<S>(mat: &Option<Mat<f64>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match mat {
            Some(m) => {
                let payload = Some((
                    m.nrows(),
                    m.ncols(),
                    so_linalg::mat_to_row_major(m.as_ref()),
                ));
                payload.serialize(serializer)
            }
            None => None::<(usize, usize, Vec<f64>)>.serialize(serializer),
        }
    }

    pub(super) fn deserialize<'de, D>(deserializer: D) -> Result<Option<Mat<f64>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt = Option::<(usize, usize, Vec<f64>)>::deserialize(deserializer)?;
        match opt {
            None => Ok(None),
            Some((r, c, data)) => so_linalg::mat_from_row_major(&data, r, c)
                .map(Some)
                .map_err(serde::de::Error::custom),
        }
    }
}

impl DiscoveryResult {
    /// Format a concise human-readable discovery summary.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DiscoveryResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let adj = self.graph.endpoints();
        let d = self.n_vars;
        let mut n_edges = 0usize;
        let mut n_dir = 0usize;
        for (i, row) in adj.iter().enumerate().take(d) {
            for &ep in row.iter().take(d).skip(i + 1) {
                if ep != Endpoint::None {
                    n_edges += 1;
                }
            }
            for (j, &ep) in row.iter().enumerate().take(d) {
                if ep == Endpoint::Arrow && adj[j][i] == Endpoint::Tail {
                    n_dir += 1;
                }
            }
        }
        write!(
            f,
            "DiscoveryResult(alg={}, d={}, n={}, edges={}, directed={}, varsortability={:.4}, standardized={}, ci_tests={})",
            self.algorithm,
            self.n_vars,
            self.n_obs,
            n_edges,
            n_dir,
            self.varsortability,
            self.standardize_inputs,
            self.n_ci_tests
        )
    }
}

// ============================================================================
// 2. Varsortability Guard & Graph Evaluation Metrics
// ============================================================================

/// Compute Reisach, Seiler & Weichwald (2021) varsortability diagnostic in $[0, 1]$ for
/// data matrix `x` ($n \times d$) and binary directed adjacency matrix `directed_adj`
/// ($A_{ij} = \mathbf{1}\{i \to j\}$).
///
/// Returns `0.5` when there are no directed paths (or when all column variances are equal,
/// e.g. on standardized inputs).
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions or non-finite data.
pub fn varsortability(x: MatRef<'_, f64>, directed_adj: &[Vec<bool>]) -> SoResult<f64> {
    let n = x.nrows();
    let d = x.ncols();
    if n < 2 || d == 0 {
        return Err(SoError::InsufficientObservations {
            context: "varsortability".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if directed_adj.len() != d || directed_adj.iter().any(|row| row.len() != d) {
        return Err(SoError::DimensionMismatch {
            context: "varsortability directed_adj".to_owned(),
            expected: d,
            actual: directed_adj.len(),
        });
    }
    validate_finite_mat("varsortability x", x)?;

    let nf = n as f64;
    let mut vars = vec![0.0_f64; d];
    for j in 0..d {
        let mean = (0..n).map(|i| x[(i, j)]).sum::<f64>() / nf;
        let var = (0..n)
            .map(|i| {
                let diff = x[(i, j)] - mean;
                diff * diff
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        vars[j] = var.max(0.0);
    }

    let a_mat = Mat::from_fn(d, d, |i, j| if directed_adj[i][j] { 1.0 } else { 0.0 });
    let mut power = a_mat.clone();
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for k in 1..d {
        if k > 1 {
            power = mat_mul(power.as_ref(), a_mat.as_ref())?;
        }
        let mut any_pos = false;
        for i in 0..d {
            for j in 0..d {
                let cnt = power[(i, j)];
                if cnt > 0.0 {
                    any_pos = true;
                    den += cnt;
                    let scale = vars[i].abs().max(vars[j].abs()).max(1.0);
                    if (vars[i] - vars[j]).abs() <= 1e-12 * scale {
                        num += 0.5 * cnt;
                    } else if vars[i] < vars[j] {
                        num += cnt;
                    }
                }
            }
        }
        if !any_pos {
            break;
        }
    }

    if den <= 0.0 {
        Ok(0.5)
    } else {
        Ok((num / den).clamp(0.0, 1.0))
    }
}

/// Structural Hamming Distance (SHD) between two graphs (DAG, CPDAG, or PAG):
/// counts unordered pairs $\{i, j\}$ ($i < j$) whose ordered endpoint pair
/// `(mark(i, j), mark(j, i))` differs.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if the graphs have different node counts.
pub fn structural_hamming_distance(
    est: &DiscoveryGraph,
    truth: &DiscoveryGraph,
) -> SoResult<usize> {
    let d = est.n_nodes();
    if truth.n_nodes() != d {
        return Err(SoError::DimensionMismatch {
            context: "structural_hamming_distance".to_owned(),
            expected: d,
            actual: truth.n_nodes(),
        });
    }
    let e_adj = est.endpoints();
    let t_adj = truth.endpoints();
    let mut shd = 0usize;
    for i in 0..d {
        for j in (i + 1)..d {
            if (e_adj[i][j], e_adj[j][i]) != (t_adj[i][j], t_adj[j][i]) {
                shd += 1;
            }
        }
    }
    Ok(shd)
}

/// Undirected skeleton F1 score comparing unordered adjacencies $\{i, j\}$ ($i < j$).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if node counts differ.
pub fn skeleton_f1(est: &DiscoveryGraph, truth: &DiscoveryGraph) -> SoResult<f64> {
    let d = est.n_nodes();
    if truth.n_nodes() != d {
        return Err(SoError::DimensionMismatch {
            context: "skeleton_f1".to_owned(),
            expected: d,
            actual: truth.n_nodes(),
        });
    }
    let e_adj = est.endpoints();
    let t_adj = truth.endpoints();
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    for i in 0..d {
        for j in (i + 1)..d {
            let e_has = e_adj[i][j] != Endpoint::None;
            let t_has = t_adj[i][j] != Endpoint::None;
            match (e_has, t_has) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_cnt += 1,
                (false, false) => {}
            }
        }
    }
    let denom = 2 * tp + fp + fn_cnt;
    if denom == 0 {
        Ok(1.0)
    } else {
        Ok((2 * tp) as f64 / (denom as f64))
    }
}

/// Orientation F1 score comparing ordered arrowheads `(i, j)` (`mark(i, j) == Arrow`),
/// matching directed edges for DAG/CPDAG and oriented arrowheads for PAG.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if node counts differ.
pub fn orientation_f1(est: &DiscoveryGraph, truth: &DiscoveryGraph) -> SoResult<f64> {
    let d = est.n_nodes();
    if truth.n_nodes() != d {
        return Err(SoError::DimensionMismatch {
            context: "orientation_f1".to_owned(),
            expected: d,
            actual: truth.n_nodes(),
        });
    }
    let e_adj = est.endpoints();
    let t_adj = truth.endpoints();
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    for i in 0..d {
        for j in 0..d {
            if i == j {
                continue;
            }
            let e_arr = e_adj[i][j] == Endpoint::Arrow;
            let t_arr = t_adj[i][j] == Endpoint::Arrow;
            match (e_arr, t_arr) {
                (true, true) => tp += 1,
                (true, false) => fp += 1,
                (false, true) => fn_cnt += 1,
                (false, false) => {}
            }
        }
    }
    let denom = 2 * tp + fp + fn_cnt;
    if denom == 0 {
        Ok(1.0)
    } else {
        Ok((2 * tp) as f64 / (denom as f64))
    }
}

// ============================================================================
// 3. Conditional Independence Tests (FisherZ, Gsq, Kci, Rcit)
// ============================================================================

/// Conditional independence test specification for constraint-based causal discovery.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CiTest {
    /// Gaussian partial correlation with Fisher $z$-transform (default).
    #[default]
    FisherZ,
    /// Discrete contingency-table $G^2$ log-likelihood ratio test.
    Gsq,
    /// Kernel Conditional Independence test (Zhang et al. 2011) with optional RBF precision `gamma`
    /// (`None` selects the `causal-learn` empirical heuristic bandwidth).
    Kci {
        /// Optional RBF precision $\gamma = 1/(2\sigma^2)$ (`None` = empirical heuristic).
        gamma: Option<f64>,
    },
    /// Randomized Conditional Independence Test (Strobl et al. 2019) using `num_f` Random Fourier Features.
    Rcit {
        /// Number of random Fourier features for conditioning set $Z$ (default `25`).
        num_f: usize,
        /// Deterministic seed for random Fourier features.
        seed: u64,
    },
}

/// Output of a conditional independence test $X_a \perp X_b \mid X_S$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CiTestResult {
    /// Test statistic ($z$, $G^2$, $V_{\text{UI}}/V_{\text{CI}}$, or $T_{\text{RCIT}}$).
    pub statistic: f64,
    /// Upper-tail / two-sided $p$-value in `[0, 1]`.
    pub p_value: f64,
    /// Optional degrees of freedom (populated by `Gsq`).
    pub df: Option<f64>,
}

fn default_node_names(d: usize, names: Option<&[String]>) -> SoResult<Vec<String>> {
    match names {
        Some(v) => {
            if v.len() != d {
                return Err(SoError::DimensionMismatch {
                    context: "node names".to_owned(),
                    expected: d,
                    actual: v.len(),
                });
            }
            Ok(v.to_vec())
        }
        None => Ok((0..d).map(|j| format!("X{j}")).collect()),
    }
}

/// Standardize columns of `x` to zero mean and unit sample standard deviation (`ddof = 1`);
/// constant columns become `0.0`.
fn zscore_matrix(x: MatRef<'_, f64>) -> Mat<f64> {
    let n = x.nrows();
    let d = x.ncols();
    let nf = n as f64;
    let denom = ((n.saturating_sub(1)).max(1)) as f64;
    let mut out = Mat::<f64>::zeros(n, d);
    for j in 0..d {
        let mean = (0..n).map(|i| x[(i, j)]).sum::<f64>() / nf;
        let var = (0..n)
            .map(|i| {
                let diff = x[(i, j)] - mean;
                diff * diff
            })
            .sum::<f64>()
            / denom;
        let sd = var.max(0.0).sqrt();
        if sd > 1e-15 {
            for i in 0..n {
                out[(i, j)] = (x[(i, j)] - mean) / sd;
            }
        }
    }
    out
}

/// Compute sample covariance matrix (`ddof = 1` or `0`) in $O(n d^2)$ via `gram_xtx`.
fn sample_covariance(x: MatRef<'_, f64>, ddof: usize) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let d = x.ncols();
    if n <= ddof {
        return Err(SoError::InsufficientObservations {
            context: "sample_covariance".to_owned(),
            required: ddof + 1,
            actual: n,
        });
    }
    let nf = n as f64;
    let mut xc = Mat::<f64>::zeros(n, d);
    for j in 0..d {
        let mean = (0..n).map(|i| x[(i, j)]).sum::<f64>() / nf;
        for i in 0..n {
            xc[(i, j)] = x[(i, j)] - mean;
        }
    }
    let mut gram = so_linalg::gram_xtx(xc.as_ref())?;
    so_linalg::mat_scal_in_place(1.0 / ((n - ddof) as f64), gram.as_mut())?;
    Ok(gram)
}

/// Cached sample covariance for $O(|S|^3)$ Fisher-$z$ partial correlation queries.
struct FisherZCache {
    cov: Mat<f64>,
    n: usize,
}

impl FisherZCache {
    fn new(x: MatRef<'_, f64>) -> SoResult<Self> {
        let cov = sample_covariance(x, 1)?;
        Ok(Self { cov, n: x.nrows() })
    }

    fn test(&self, a: usize, b: usize, cond: &[usize]) -> SoResult<CiTestResult> {
        let k = cond.len();
        if self.n <= k + 3 {
            return Ok(CiTestResult {
                statistic: 0.0,
                p_value: 1.0,
                df: None,
            });
        }
        let (o00, o01, o11) = if k == 0 {
            (self.cov[(a, a)], self.cov[(a, b)], self.cov[(b, b)])
        } else {
            let mut s_ss = Mat::from_fn(k, k, |r, c| self.cov[(cond[r], cond[c])]);
            let rhs = Mat::from_fn(k, 2, |r, c| {
                let target = if c == 0 { a } else { b };
                self.cov[(cond[r], target)]
            });
            let sol = match CholeskySolver::factor(s_ss.as_ref()) {
                Ok(chol) => chol.solve_mat(rhs.as_ref())?,
                Err(_) => {
                    let trace_avg = (0..k).map(|i| s_ss[(i, i)]).sum::<f64>() / (k as f64);
                    let jitter = 1e-10 * trace_avg.abs().max(1.0);
                    for i in 0..k {
                        s_ss[(i, i)] += jitter;
                    }
                    let qr = ColPivQrSolver::factor(s_ss.as_ref(), None)?;
                    let c0 = col_to_vec(
                        qr.solve_ls(col_ref_from_slice(
                            &(0..k).map(|r| rhs[(r, 0)]).collect::<Vec<_>>(),
                        ))?
                        .as_ref(),
                    );
                    let c1 = col_to_vec(
                        qr.solve_ls(col_ref_from_slice(
                            &(0..k).map(|r| rhs[(r, 1)]).collect::<Vec<_>>(),
                        ))?
                        .as_ref(),
                    );
                    Mat::from_fn(k, 2, |r, c| if c == 0 { c0[r] } else { c1[r] })
                }
            };
            let mut q00 = 0.0_f64;
            let mut q01 = 0.0_f64;
            let mut q11 = 0.0_f64;
            for r in 0..k {
                q00 += rhs[(r, 0)] * sol[(r, 0)];
                q01 += rhs[(r, 0)] * sol[(r, 1)];
                q11 += rhs[(r, 1)] * sol[(r, 1)];
            }
            (
                self.cov[(a, a)] - q00,
                self.cov[(a, b)] - q01,
                self.cov[(b, b)] - q11,
            )
        };

        let denom = (o00.max(0.0) * o11.max(0.0)).sqrt();
        if !denom.is_finite() || denom <= 1e-15 {
            return Ok(CiTestResult {
                statistic: 0.0,
                p_value: 1.0,
                df: None,
            });
        }
        let rho = (o01 / denom).clamp(-(1.0 - 1e-15), 1.0 - 1e-15);
        let z = 0.5 * ((self.n - k - 3) as f64).sqrt() * ((1.0 + rho) / (1.0 - rho)).ln();
        let p = erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0);
        Ok(CiTestResult {
            statistic: z,
            p_value: p,
            df: None,
        })
    }
}

/// Discrete $G^2$ log-likelihood ratio conditional independence test.
fn gsq_test(x: MatRef<'_, f64>, a: usize, b: usize, cond: &[usize]) -> CiTestResult {
    let n = x.nrows();
    // Group rows by conditioning tuple s.
    let mut strata: BTreeMap<Vec<i64>, Vec<(i64, i64)>> = BTreeMap::new();
    for i in 0..n {
        let key: Vec<i64> = cond.iter().map(|&c| x[(i, c)].round() as i64).collect();
        let va = x[(i, a)].round() as i64;
        let vb = x[(i, b)].round() as i64;
        strata.entry(key).or_default().push((va, vb));
    }

    let mut g2 = 0.0_f64;
    let mut df_total = 0usize;
    for pairs in strata.values() {
        let n_s = pairs.len() as f64;
        if n_s <= 0.0 {
            continue;
        }
        let mut counts_u: BTreeMap<i64, usize> = BTreeMap::new();
        let mut counts_v: BTreeMap<i64, usize> = BTreeMap::new();
        let mut counts_uv: BTreeMap<(i64, i64), usize> = BTreeMap::new();
        for &(u, v) in pairs {
            *counts_u.entry(u).or_insert(0) += 1;
            *counts_v.entry(v).or_insert(0) += 1;
            *counts_uv.entry((u, v)).or_insert(0) += 1;
        }
        let r_a = counts_u.len();
        let r_b = counts_v.len();
        if r_a > 1 && r_b > 1 {
            df_total += (r_a - 1) * (r_b - 1);
            for (&(u, v), &n_uv) in &counts_uv {
                let nuv_f = n_uv as f64;
                let nu_f = counts_u[&u] as f64;
                let nv_f = counts_v[&v] as f64;
                g2 += 2.0 * nuv_f * ((nuv_f * n_s) / (nu_f * nv_f)).ln();
            }
        }
    }
    let g2 = g2.max(0.0);
    let p_value = if df_total == 0 {
        1.0
    } else {
        gammaincc(0.5 * (df_total as f64), 0.5 * g2).clamp(0.0, 1.0)
    };
    CiTestResult {
        statistic: g2,
        p_value,
        df: Some(df_total as f64),
    }
}

/// Build an $n \times n$ RBF Gram matrix $K_{ij} = \exp(-\gamma \|w_i - w_j\|_2^2)$ and double-center
/// $\tilde{K} = H K H$ in $O(n^2)$ memory-friendly operations.
fn centered_rbf_gram(w: MatRef<'_, f64>, gamma: f64) -> Mat<f64> {
    let n = w.nrows();
    let p = w.ncols();
    let mut k = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        k[(i, i)] = 1.0;
        for j in (i + 1)..n {
            let mut sq = 0.0_f64;
            for c in 0..p {
                let d = w[(i, c)] - w[(j, c)];
                sq += d * d;
            }
            let val = (-gamma * sq).exp();
            k[(i, j)] = val;
            k[(j, i)] = val;
        }
    }
    let nf = n as f64;
    let mut row_means = vec![0.0_f64; n];
    let mut grand = 0.0_f64;
    for i in 0..n {
        let mut s = 0.0_f64;
        for j in 0..n {
            s += k[(i, j)];
        }
        row_means[i] = s / nf;
        grand += row_means[i];
    }
    grand /= nf;
    for i in 0..n {
        for j in 0..n {
            k[(i, j)] = k[(i, j)] - row_means[i] - row_means[j] + grand;
        }
    }
    k
}

/// Gamma-approximation upper-tail p-value for positive quadratic form $T$ with mean $\mu$ and variance $\sigma^2$.
fn gamma_approx_p_value(stat: f64, mean: f64, var: f64) -> f64 {
    if !stat.is_finite() || stat <= 0.0 {
        return 1.0;
    }
    if !mean.is_finite() || !var.is_finite() || mean <= 1e-15 || var <= 1e-15 {
        return if stat > 1e-12 { 0.0 } else { 1.0 };
    }
    let k_shape = (mean * mean) / var;
    let x_scaled = stat * mean / var;
    if !k_shape.is_finite() || !x_scaled.is_finite() || k_shape <= 0.0 {
        return 1.0;
    }
    gammaincc(k_shape, x_scaled.max(0.0)).clamp(0.0, 1.0)
}

/// Kernel Conditional Independence test (`Kci`) matching `causal-learn` with exact $O(n^2)$ Hadamard null.
fn kci_test(
    x_std: MatRef<'_, f64>,
    a: usize,
    b: usize,
    cond: &[usize],
    gamma_opt: Option<f64>,
) -> SoResult<CiTestResult> {
    let n = x_std.nrows();
    let nf = n as f64;
    let y_mat = Mat::from_fn(n, 1, |i, _| x_std[(i, b)]);

    if cond.is_empty() {
        let x_mat = Mat::from_fn(n, 1, |i, _| x_std[(i, a)]);
        let sigma = if n < 200 {
            0.8
        } else if n < 1200 {
            0.5
        } else {
            0.3
        };
        let gamma = gamma_opt.unwrap_or(1.0 / (2.0 * sigma * sigma));
        let kx = centered_rbf_gram(x_mat.as_ref(), gamma);
        let ky = centered_rbf_gram(y_mat.as_ref(), gamma);

        let mut v_ui = 0.0_f64;
        let mut tr_x = 0.0_f64;
        let mut tr_y = 0.0_f64;
        let mut fro_x2 = 0.0_f64;
        let mut fro_y2 = 0.0_f64;
        for i in 0..n {
            tr_x += kx[(i, i)];
            tr_y += ky[(i, i)];
            for j in 0..n {
                let xij = kx[(i, j)];
                let yij = ky[(i, j)];
                v_ui += xij * yij;
                fro_x2 += xij * xij;
                fro_y2 += yij * yij;
            }
        }
        let mu = (tr_x * tr_y) / nf;
        let var = 2.0 * (fro_x2 * fro_y2) / (nf * nf);
        let p = gamma_approx_p_value(v_ui, mu, var);
        return Ok(CiTestResult {
            statistic: v_ui,
            p_value: p,
            df: None,
        });
    }

    let dz = cond.len();
    let x_aug = Mat::from_fn(n, 1 + dz, |i, c| {
        if c == 0 {
            x_std[(i, a)]
        } else {
            0.5 * x_std[(i, cond[c - 1])]
        }
    });
    let z_mat = Mat::from_fn(n, dz, |i, c| x_std[(i, cond[c])]);

    let sigma = if n < 200 {
        1.2
    } else if n < 1200 {
        0.7
    } else {
        0.4
    };
    let gamma = gamma_opt.unwrap_or(1.0 / (2.0 * sigma * sigma * (dz as f64)));

    let kx = centered_rbf_gram(x_aug.as_ref(), gamma);
    let ky = centered_rbf_gram(y_mat.as_ref(), gamma);
    let kz = centered_rbf_gram(z_mat.as_ref(), gamma);

    let eps = 1e-3_f64;
    let kz_reg = Mat::from_fn(n, n, |i, j| kz[(i, j)] + if i == j { eps } else { 0.0 });
    let chol = CholeskySolver::factor(kz_reg.as_ref())?;
    let mut r_z = chol.inverse()?;
    so_linalg::mat_scal_in_place(eps, r_z.as_mut())?;

    let kxz_tmp = mat_mul(r_z.as_ref(), kx.as_ref())?;
    let mut kxz = mat_mul(kxz_tmp.as_ref(), r_z.as_ref())?;
    symmetrize(&mut kxz)?;

    let kyz_tmp = mat_mul(r_z.as_ref(), ky.as_ref())?;
    let mut kyz = mat_mul(kyz_tmp.as_ref(), r_z.as_ref())?;
    symmetrize(&mut kyz)?;

    let mut v_ci = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            v_ci += kxz[(i, j)] * kyz[(i, j)];
        }
    }

    // Spectral clipping <= 1e-5 * lambda_max -> Hadamard null M = K_xz^+ o K_yz^+.
    let clip_psd = |mat: MatRef<'_, f64>| -> SoResult<Mat<f64>> {
        let eig = SymEigSolver::factor(mat)?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        let lmax = vals.iter().copied().fold(0.0_f64, f64::max);
        let thresh = 1e-5 * lmax;
        let kept: Vec<usize> = vals
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > thresh)
            .map(|(idx, _)| idx)
            .collect();
        if kept.is_empty() {
            return Ok(Mat::<f64>::zeros(n, n));
        }
        let u_scaled = Mat::from_fn(n, kept.len(), |i, col| {
            let idx = kept[col];
            vecs[(i, idx)] * vals[idx].sqrt()
        });
        mat_mul_t(u_scaled.as_ref(), u_scaled.as_ref())
    };

    let kxz_pos = clip_psd(kxz.as_ref())?;
    let kyz_pos = clip_psd(kyz.as_ref())?;

    let mut mu = 0.0_f64;
    let mut fro_m2 = 0.0_f64;
    for i in 0..n {
        let mii = kxz_pos[(i, i)] * kyz_pos[(i, i)];
        mu += mii;
        for j in 0..n {
            let mij = kxz_pos[(i, j)] * kyz_pos[(i, j)];
            fro_m2 += mij * mij;
        }
    }
    let var = 2.0 * fro_m2;
    let p = gamma_approx_p_value(v_ci, mu, var);
    Ok(CiTestResult {
        statistic: v_ci,
        p_value: p,
        df: None,
    })
}

/// Median Euclidean pairwise distance on at most `max_rows` rows (fallback `1.0`).
fn median_pairwise_dist(w: MatRef<'_, f64>, max_rows: usize) -> f64 {
    let m = w.nrows().min(max_rows);
    let p = w.ncols();
    if m < 2 {
        return 1.0;
    }
    let mut dists = Vec::with_capacity(m * (m - 1) / 2);
    for i in 0..m {
        for j in (i + 1)..m {
            let mut sq = 0.0_f64;
            for c in 0..p {
                let d = w[(i, c)] - w[(j, c)];
                sq += d * d;
            }
            if sq > 0.0 {
                dists.push(sq.sqrt());
            }
        }
    }
    if dists.is_empty() {
        return 1.0;
    }
    dists.sort_by(f64::total_cmp);
    let med = dists[dists.len() / 2];
    if med > 1e-12 && med.is_finite() {
        med
    } else {
        1.0
    }
}

/// Draw Random Fourier Features $\Phi_W = \sqrt{2/m} \cos(W \Omega + \mathbf{1} b^\top)$
/// and z-score each feature column.
fn rff_features(w: MatRef<'_, f64>, m_feat: usize, sigma: f64, rng: &mut SoRng) -> Mat<f64> {
    let n = w.nrows();
    let p = w.ncols();
    let inv_sig = 1.0 / sigma.max(1e-8);
    let omega = Mat::from_fn(p, m_feat, |_, _| rng.standard_normal() * inv_sig);
    let bias: Vec<f64> = (0..m_feat).map(|_| rng.next_f64() * 2.0 * PI).collect();
    let scale = (2.0 / (m_feat as f64)).sqrt();
    let raw = Mat::from_fn(n, m_feat, |i, f| {
        let mut dot = bias[f];
        for c in 0..p {
            dot += w[(i, c)] * omega[(c, f)];
        }
        scale * dot.cos()
    });
    zscore_matrix(raw.as_ref())
}

/// Randomized Conditional Independence Test (Strobl et al. 2019).
fn rcit_test(
    x_std: MatRef<'_, f64>,
    a: usize,
    b: usize,
    cond: &[usize],
    num_f: usize,
    seed: u64,
) -> SoResult<CiTestResult> {
    if num_f == 0 {
        return Err(SoError::InvalidInput(
            "CiTest::Rcit requires num_f >= 1".to_owned(),
        ));
    }
    let n = x_std.nrows();
    let nf = n as f64;
    let mx = 5usize;
    let my = 5usize;
    let mut rng = SoRng::seed(
        seed ^ ((a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
    );

    let y_mat = Mat::from_fn(n, 1, |i, _| x_std[(i, b)]);
    let sig_y = median_pairwise_dist(y_mat.as_ref(), 500);
    let phi_y = rff_features(y_mat.as_ref(), my, sig_y, &mut rng);

    let (rx, ry) = if cond.is_empty() {
        let x_mat = Mat::from_fn(n, 1, |i, _| x_std[(i, a)]);
        let sig_x = median_pairwise_dist(x_mat.as_ref(), 500);
        let phi_x = rff_features(x_mat.as_ref(), mx, sig_x, &mut rng);
        (phi_x, phi_y)
    } else {
        let dz = cond.len();
        let x_aug = Mat::from_fn(n, 1 + dz, |i, c| {
            if c == 0 {
                x_std[(i, a)]
            } else {
                x_std[(i, cond[c - 1])]
            }
        });
        let z_mat = Mat::from_fn(n, dz, |i, c| x_std[(i, cond[c])]);
        let sig_x = median_pairwise_dist(x_aug.as_ref(), 500);
        let sig_z = median_pairwise_dist(z_mat.as_ref(), 500);
        let phi_x = rff_features(x_aug.as_ref(), mx, sig_x, &mut rng);
        let phi_z = rff_features(z_mat.as_ref(), num_f, sig_z, &mut rng);

        // Ridge residualization: R = Phi - Phi_Z (Phi_Z^T Phi_Z + 1e-3 * n * I)^{-1} Phi_Z^T Phi.
        let mut g_zz = so_linalg::gram_xtx(phi_z.as_ref())?;
        for k in 0..num_f {
            g_zz[(k, k)] += 1e-3 * nf;
        }
        let chol = CholeskySolver::factor(g_zz.as_ref())?;
        let residualize = |phi: MatRef<'_, f64>| -> SoResult<Mat<f64>> {
            let p_cols = phi.ncols();
            let zt_phi = Mat::from_fn(num_f, p_cols, |r, c| {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += phi_z[(i, r)] * phi[(i, c)];
                }
                acc
            });
            let coef = chol.solve_mat(zt_phi.as_ref())?;
            let fitted = mat_mul(phi_z.as_ref(), coef.as_ref())?;
            Ok(Mat::from_fn(n, p_cols, |i, c| phi[(i, c)] - fitted[(i, c)]))
        };
        (residualize(phi_x.as_ref())?, residualize(phi_y.as_ref())?)
    };

    // T_RCIT = (1/n) ||R_x^T R_y||_F^2
    let mut stat = 0.0_f64;
    for r in 0..mx {
        for c in 0..my {
            let mut acc = 0.0_f64;
            for i in 0..n {
                acc += rx[(i, r)] * ry[(i, c)];
            }
            stat += acc * acc;
        }
    }
    stat /= nf;

    // Covariance of vec(r_{x,i} \otimes r_{y,i}) in R^{(mx*my) x (mx*my)}
    let q = mx * my;
    let prod = Mat::from_fn(n, q, |i, col| rx[(i, col / my)] * ry[(i, col % my)]);
    let omega = sample_covariance(prod.as_ref(), 1)?;
    let mut mu = 0.0_f64;
    let mut fro2 = 0.0_f64;
    for r in 0..q {
        mu += omega[(r, r)];
        for c in 0..q {
            fro2 += omega[(r, c)] * omega[(r, c)];
        }
    }
    let var = 2.0 * fro2;
    let p_value = gamma_approx_p_value(stat, mu, var);
    Ok(CiTestResult {
        statistic: stat,
        p_value,
        df: None,
    })
}

/// Evaluate a conditional independence test $X_a \perp X_b \mid X_{\text{cond}}$ on data matrix `x`.
///
/// # Errors
///
/// Returns [`SoError`] on invalid column indices, non-finite inputs, or numerical failure.
pub fn ci_test(
    x: MatRef<'_, f64>,
    a: usize,
    b: usize,
    cond: &[usize],
    test: CiTest,
) -> SoResult<CiTestResult> {
    let n = x.nrows();
    let d = x.ncols();
    if n < 4 || d < 2 {
        return Err(SoError::InsufficientObservations {
            context: "ci_test".to_owned(),
            required: 4,
            actual: n,
        });
    }
    if a >= d || b >= d || a == b {
        return Err(SoError::InvalidInput(format!(
            "ci_test: invalid variable indices a={a}, b={b} for d={d}"
        )));
    }
    for &c in cond {
        if c >= d || c == a || c == b {
            return Err(SoError::InvalidInput(format!(
                "ci_test: invalid conditioning variable {c}"
            )));
        }
    }
    validate_finite_mat("ci_test x", x)?;
    match test {
        CiTest::FisherZ => {
            let cache = FisherZCache::new(x)?;
            cache.test(a, b, cond)
        }
        CiTest::Gsq => Ok(gsq_test(x, a, b, cond)),
        CiTest::Kci { gamma } => {
            let xs = zscore_matrix(x);
            kci_test(xs.as_ref(), a, b, cond, gamma)
        }
        CiTest::Rcit { num_f, seed } => {
            let xs = zscore_matrix(x);
            rcit_test(xs.as_ref(), a, b, cond, num_f, seed)
        }
    }
}

/// Internal reusable CI oracle caching covariance / z-scored data across thousands of PC/FCI tests.
struct CiOracle<'a> {
    raw: MatRef<'a, f64>,
    std_mat: Option<Mat<f64>>,
    fisher: Option<FisherZCache>,
    test: CiTest,
    n_tests: usize,
}

impl<'a> CiOracle<'a> {
    fn new(x: MatRef<'a, f64>, test: CiTest) -> SoResult<Self> {
        let (std_mat, fisher) = match test {
            CiTest::FisherZ => (None, Some(FisherZCache::new(x)?)),
            CiTest::Gsq => (None, None),
            CiTest::Kci { .. } | CiTest::Rcit { .. } => (Some(zscore_matrix(x)), None),
        };
        Ok(Self {
            raw: x,
            std_mat,
            fisher,
            test,
            n_tests: 0,
        })
    }

    fn p_value(&mut self, a: usize, b: usize, cond: &[usize]) -> SoResult<f64> {
        self.n_tests += 1;
        let res = match self.test {
            CiTest::FisherZ => {
                let Some(ref fz) = self.fisher else {
                    return Err(SoError::InvalidInput("missing FisherZ cache".to_owned()));
                };
                fz.test(a, b, cond)?
            }
            CiTest::Gsq => gsq_test(self.raw, a, b, cond),
            CiTest::Kci { gamma } => {
                let Some(ref xs) = self.std_mat else {
                    return Err(SoError::InvalidInput("missing zscore cache".to_owned()));
                };
                kci_test(xs.as_ref(), a, b, cond, gamma)?
            }
            CiTest::Rcit { num_f, seed } => {
                let Some(ref xs) = self.std_mat else {
                    return Err(SoError::InvalidInput("missing zscore cache".to_owned()));
                };
                rcit_test(xs.as_ref(), a, b, cond, num_f, seed)?
            }
        };
        Ok(res.p_value)
    }
}

/// Enumerate all subsets of `items` of exact cardinality `k` in lexicographic order.
fn subsets_of_size(items: &[usize], k: usize) -> Vec<Vec<usize>> {
    if k == 0 {
        return vec![Vec::new()];
    }
    if k > items.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    fn rec(
        items: &[usize],
        start: usize,
        k: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let rem = k - cur.len();
        for idx in start..=(items.len() - rem) {
            cur.push(items[idx]);
            rec(items, idx + 1, k, cur, out);
            cur.pop();
        }
    }
    rec(items, 0, k, &mut cur, &mut out);
    out
}

type SepsetMap = BTreeMap<(usize, usize), Vec<usize>>;
type SkeletonOutput = (Vec<Vec<bool>>, SepsetMap);

/// Shared Stable-PC skeleton discovery returning `(adj_bool, sepset)`.
fn stable_pc_skeleton(
    d: usize,
    alpha: f64,
    max_cond_set: Option<usize>,
    oracle: &mut CiOracle<'_>,
) -> SoResult<SkeletonOutput> {
    let mut adj = vec![vec![true; d]; d];
    for (i, row) in adj.iter_mut().enumerate() {
        row[i] = false;
    }
    let mut sepset: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    let max_l = max_cond_set.unwrap_or(d.saturating_sub(2));

    for l in 0..=max_l {
        // Stable-PC: snapshot adjacencies at the beginning of level l.
        let adj_snap = adj.clone();
        let mut any_eligible = false;
        for i in 0..d {
            let nbrs: Vec<usize> = (0..d).filter(|&k| adj_snap[i][k]).collect();
            if nbrs.len() <= l {
                continue;
            }
            for &j in &nbrs {
                if !adj[i][j] {
                    continue;
                }
                let others: Vec<usize> = nbrs.iter().copied().filter(|&k| k != j).collect();
                if others.len() < l {
                    continue;
                }
                any_eligible = true;
                for cond in subsets_of_size(&others, l) {
                    let pval = oracle.p_value(i, j, &cond)?;
                    if pval > alpha {
                        adj[i][j] = false;
                        adj[j][i] = false;
                        let key = if i < j { (i, j) } else { (j, i) };
                        sepset.entry(key).or_insert(cond);
                        break;
                    }
                }
            }
        }
        if !any_eligible {
            break;
        }
    }
    Ok((adj, sepset))
}

fn sepset_contains(
    sepset: &BTreeMap<(usize, usize), Vec<usize>>,
    i: usize,
    j: usize,
    k: usize,
) -> bool {
    let key = if i < j { (i, j) } else { (j, i) };
    sepset.get(&key).is_some_and(|s| s.contains(&k))
}

// ============================================================================
// 4. PcAlgorithm — Stable-PC + Meek R1–R4 -> Cpdag
// ============================================================================

/// Configuration for [`PcAlgorithm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcConfig {
    /// Conditional independence test (default `CiTest::FisherZ`).
    pub ci_test: CiTest,
    /// Independence significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional maximum conditioning set size (`None` = unconstrained).
    pub max_cond_set: Option<usize>,
    /// Standardize inputs to zero mean / unit variance before discovery (default `false`).
    pub standardize_inputs: bool,
}

impl Default for PcConfig {
    fn default() -> Self {
        Self {
            ci_test: CiTest::FisherZ,
            alpha: 0.05,
            max_cond_set: None,
            standardize_inputs: false,
        }
    }
}

impl PcConfig {
    /// Create a fluent [`PcConfigBuilder`].
    #[must_use]
    pub fn builder() -> PcConfigBuilder {
        PcConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        validate_alpha("PcConfig", self.alpha)
    }
}

/// Fluent [`ConfigBuilder`] for [`PcConfig`].
#[derive(Debug, Clone, Default)]
pub struct PcConfigBuilder {
    config: PcConfig,
}

impl PcConfigBuilder {
    /// Set conditional independence test.
    #[must_use]
    pub fn with_ci_test(mut self, ci_test: CiTest) -> Self {
        self.config.ci_test = ci_test;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set optional maximum conditioning set size.
    #[must_use]
    pub fn with_max_cond_set(mut self, max_cond_set: Option<usize>) -> Self {
        self.config.max_cond_set = max_cond_set;
        self
    }

    /// Set whether to standardize inputs before running PC.
    #[must_use]
    pub fn with_standardize_inputs(mut self, standardize_inputs: bool) -> Self {
        self.config.standardize_inputs = standardize_inputs;
        self
    }
}

impl ConfigBuilder for PcConfigBuilder {
    type Config = PcConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Order-independent Stable-PC causal discovery algorithm emitting a [`Cpdag`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PcAlgorithm;

impl PcAlgorithm {
    /// Create a fluent [`PcConfigBuilder`].
    #[must_use]
    pub fn builder() -> PcConfigBuilder {
        PcConfigBuilder::default()
    }

    /// Run Stable-PC discovery on data matrix `x` ($n \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or CI test failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        node_names: Option<&[String]>,
        config: &PcConfig,
    ) -> SoResult<DiscoveryResult> {
        config.validate()?;
        let n = x.nrows();
        let d = x.ncols();
        if n < 4 || d < 2 {
            return Err(SoError::InsufficientObservations {
                context: "PcAlgorithm::fit".to_owned(),
                required: 4,
                actual: n,
            });
        }
        validate_finite_mat("PcAlgorithm::fit x", x)?;
        let names = default_node_names(d, node_names)?;

        let x_work = if config.standardize_inputs {
            Some(zscore_matrix(x))
        } else {
            None
        };
        let x_eff = x_work.as_ref().map_or(x, Mat::as_ref);

        let mut oracle = CiOracle::new(x_eff, config.ci_test)?;
        let (skel, sepset) = stable_pc_skeleton(d, config.alpha, config.max_cond_set, &mut oracle)?;

        let mut cpdag = Cpdag::new(names);
        for (i, row) in skel.iter().enumerate() {
            for (j, &has_edge) in row.iter().enumerate().skip(i + 1) {
                if has_edge {
                    cpdag.set_undirected(i, j);
                }
            }
        }

        // Orient unshielded colliders i -> k <- j when k not in sepset(i, j).
        for k in 0..d {
            let nbrs: Vec<usize> = (0..d).filter(|&u| skel[k][u]).collect();
            for idx_a in 0..nbrs.len() {
                for idx_b in (idx_a + 1)..nbrs.len() {
                    let i = nbrs[idx_a];
                    let j = nbrs[idx_b];
                    if !skel[i][j] && !sepset_contains(&sepset, i, j, k) {
                        // Avoid creating bidirected edges if conflicting v-structures appear in finite samples.
                        if cpdag.is_undirected(i, k) {
                            cpdag.set_directed(i, k);
                        }
                        if cpdag.is_undirected(j, k) {
                            cpdag.set_directed(j, k);
                        }
                    }
                }
            }
        }

        // Close under Meek R1-R4 until fixed point.
        loop {
            let mut changed = false;
            for b in 0..d {
                for c in 0..d {
                    if !cpdag.is_undirected(b, c) {
                        continue;
                    }
                    // R1: a -> b - c, a !~ c => b -> c
                    let r1 = (0..d).any(|a| {
                        a != b && a != c && cpdag.is_directed(a, b) && !cpdag.is_adjacent(a, c)
                    });
                    // R2: b -> a -> c and b - c => b -> c
                    let r2 = (0..d).any(|a| {
                        a != b && a != c && cpdag.is_directed(b, a) && cpdag.is_directed(a, c)
                    });
                    // R3: b - c, b - a -> c, b - e -> c, a !~ e => b -> c
                    let mut r3 = false;
                    for a in 0..d {
                        if a == b
                            || a == c
                            || !cpdag.is_undirected(b, a)
                            || !cpdag.is_directed(a, c)
                        {
                            continue;
                        }
                        for e in (a + 1)..d {
                            if e == b
                                || e == c
                                || !cpdag.is_undirected(b, e)
                                || !cpdag.is_directed(e, c)
                            {
                                continue;
                            }
                            if !cpdag.is_adjacent(a, e) {
                                r3 = true;
                                break;
                            }
                        }
                        if r3 {
                            break;
                        }
                    }
                    // R4: b - c, b - e -> a -> c, e !~ c => b -> c
                    let mut r4 = false;
                    for e in 0..d {
                        if e == b || e == c || !cpdag.is_undirected(b, e) || cpdag.is_adjacent(e, c)
                        {
                            continue;
                        }
                        for a in 0..d {
                            if a == b || a == c || a == e {
                                continue;
                            }
                            if cpdag.is_directed(e, a) && cpdag.is_directed(a, c) {
                                r4 = true;
                                break;
                            }
                        }
                        if r4 {
                            break;
                        }
                    }

                    if r1 || r2 || r3 || r4 {
                        cpdag.set_directed(b, c);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let dir_bin = cpdag.to_directed_binary();
        let vs = varsortability(x_eff, &dir_bin)?;
        Ok(DiscoveryResult {
            algorithm: "pc".to_owned(),
            graph: DiscoveryGraph::Cpdag(cpdag),
            weights: None,
            causal_order: None,
            varsortability: vs,
            standardize_inputs: config.standardize_inputs,
            n_obs: n,
            n_vars: d,
            n_ci_tests: oracle.n_tests,
            score: None,
        })
    }
}

// ============================================================================
// 5. FciAlgorithm — Possible-D-Sep + Zhang (2008) R0–R10 -> Pag
// ============================================================================

/// Configuration for [`FciAlgorithm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FciConfig {
    /// Conditional independence test (default `CiTest::FisherZ`).
    pub ci_test: CiTest,
    /// Independence significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Optional maximum conditioning set size for skeleton & PDS pruning (default `Some(3)`).
    pub max_cond_set: Option<usize>,
    /// Standardize inputs before discovery (default `false`).
    pub standardize_inputs: bool,
}

impl Default for FciConfig {
    fn default() -> Self {
        Self {
            ci_test: CiTest::FisherZ,
            alpha: 0.05,
            max_cond_set: Some(3),
            standardize_inputs: false,
        }
    }
}

impl FciConfig {
    /// Create a fluent [`FciConfigBuilder`].
    #[must_use]
    pub fn builder() -> FciConfigBuilder {
        FciConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        validate_alpha("FciConfig", self.alpha)
    }
}

/// Fluent [`ConfigBuilder`] for [`FciConfig`].
#[derive(Debug, Clone, Default)]
pub struct FciConfigBuilder {
    config: FciConfig,
}

impl FciConfigBuilder {
    /// Set conditional independence test.
    #[must_use]
    pub fn with_ci_test(mut self, ci_test: CiTest) -> Self {
        self.config.ci_test = ci_test;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set optional maximum conditioning set size.
    #[must_use]
    pub fn with_max_cond_set(mut self, max_cond_set: Option<usize>) -> Self {
        self.config.max_cond_set = max_cond_set;
        self
    }

    /// Set whether to standardize inputs before running FCI.
    #[must_use]
    pub fn with_standardize_inputs(mut self, standardize_inputs: bool) -> Self {
        self.config.standardize_inputs = standardize_inputs;
        self
    }
}

impl ConfigBuilder for FciConfigBuilder {
    type Config = FciConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

fn apply_fci_r0(pag: &mut Pag, sepset: &BTreeMap<(usize, usize), Vec<usize>>) {
    let d = pag.n_nodes();
    for k in 0..d {
        let nbrs: Vec<usize> = (0..d).filter(|&u| pag.is_adjacent(k, u)).collect();
        for a in 0..nbrs.len() {
            for b in (a + 1)..nbrs.len() {
                let i = nbrs[a];
                let j = nbrs[b];
                if !pag.is_adjacent(i, j) && !sepset_contains(sepset, i, j, k) {
                    pag.adj[i][k] = Endpoint::Arrow;
                    pag.adj[j][k] = Endpoint::Arrow;
                }
            }
        }
    }
}

/// Compute Possible-D-Sep(x, y) over current PAG.
fn possible_d_sep(pag: &Pag, x: usize, y: usize) -> Vec<usize> {
    let d = pag.n_nodes();
    let mut visited_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut pds: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    for v in 0..d {
        if v != x && pag.is_adjacent(x, v) {
            if v != y {
                pds.insert(v);
            }
            visited_edges.insert((x, v));
            queue.push_back((x, v));
        }
    }

    while let Some((prev, cur)) = queue.pop_front() {
        for next in 0..d {
            if next == prev || next == cur || !pag.is_adjacent(cur, next) {
                continue;
            }
            let is_triangle = pag.is_adjacent(prev, next);
            let is_collider =
                pag.adj[prev][cur] == Endpoint::Arrow && pag.adj[next][cur] == Endpoint::Arrow;
            if (is_triangle || is_collider) && visited_edges.insert((cur, next)) {
                if next != x && next != y {
                    pds.insert(next);
                }
                queue.push_back((cur, next));
            }
        }
    }
    pds.into_iter().collect()
}

/// Check if edge `u -> v` is potentially directed (`adj[u][v] != Tail && adj[v][u] != Arrow`).
fn is_potentially_directed_step(pag: &Pag, u: usize, v: usize) -> bool {
    pag.is_adjacent(u, v) && pag.adj[u][v] != Endpoint::Tail && pag.adj[v][u] != Endpoint::Arrow
}

/// Find an uncovered path `<start, ..., end>` satisfying edge predicate `edge_ok` with optional
/// constraint on second vertex (`require_second_not_adj_end`) and minimum intermediate count.
fn find_uncovered_path<F>(
    pag: &Pag,
    start: usize,
    end: usize,
    min_intermediate: usize,
    edge_ok: F,
    require_second_not_adj_end: bool,
) -> Option<Vec<usize>>
where
    F: Fn(&Pag, usize, usize) -> bool,
{
    let d = pag.n_nodes();
    let mut stack: Vec<Vec<usize>> = vec![vec![start]];
    let mut visited_count = 0usize;
    while let Some(path) = stack.pop() {
        visited_count += 1;
        if visited_count > 2000 {
            break;
        }
        let len = path.len();
        let last = path[len - 1];
        for next in 0..d {
            if next == last || path.contains(&next) {
                continue;
            }
            if !edge_ok(pag, last, next) {
                continue;
            }
            if len >= 2 && pag.is_adjacent(path[len - 2], next) {
                continue; // must be uncovered
            }
            if len == 1 && require_second_not_adj_end && pag.is_adjacent(next, end) {
                continue;
            }
            if next == end {
                if len > min_intermediate {
                    let mut full = path.clone();
                    full.push(end);
                    return Some(full);
                }
                continue;
            }
            if len < d {
                let mut next_path = path.clone();
                next_path.push(next);
                stack.push(next_path);
            }
        }
    }
    None
}

/// Apply Zhang (2008) FCI orientation rules R4 (discriminating paths).
fn apply_fci_r4(pag: &mut Pag, sepset: &BTreeMap<(usize, usize), Vec<usize>>) -> bool {
    let d = pag.n_nodes();
    // Look for b o-* c, then search backwards through colliders that are parents of c to a node d_node !~ c.
    for b in 0..d {
        for c in 0..d {
            if b == c || !pag.is_adjacent(b, c) || pag.adj[c][b] != Endpoint::Circle {
                continue;
            }
            // Start backwards from (cur=b, prev_child=c): need a *-> b <-> ... or a *-> b where a -> c.
            // Specifically path <d_node, ..., v_k, ..., a, b, c>:
            // every node q between d_node and b is a collider (prev *-> q <-* next) AND q -> c.
            // And b must have arrowhead from a (a *-> b) unless we orient b; wait: in Zhang R4,
            // <d, ..., a, b, c> is a discriminating path for b iff:
            //   1. d !~ c, path has >= 4 vertices (so at least d, a, b, c)
            //   2. every vertex between d and c except b (i.e. a and earlier internal nodes) is a collider
            //      on the path AND a parent of c (v -> c).
            //   3. Note: b is adjacent to a and c, and a *-> b (Wait: for a to be a collider, prev *-> a <-* b,
            //      so b *-> a -> c!).
            // Let's check Zhang (2008) R4 exact condition:
            //   - a is adjacent to b with b *-> a (`pag.adj[b][a] == Arrow`) and `a -> c`!
            let mut stack: Vec<(Vec<usize>, usize)> = Vec::new();
            for a in 0..d {
                if a == b || a == c {
                    continue;
                }
                if pag.adj[b][a] == Endpoint::Arrow
                    && pag.adj[a][c] == Endpoint::Arrow
                    && pag.adj[c][a] == Endpoint::Tail
                {
                    stack.push((vec![c, b, a], a));
                }
            }
            let mut steps = 0usize;
            while let Some((rev_path, last)) = stack.pop() {
                steps += 1;
                if steps > 1000 {
                    break;
                }
                for prev in 0..d {
                    if rev_path.contains(&prev) {
                        continue;
                    }
                    // Edge prev *-> last is required so last is a collider on the path.
                    if pag.adj[prev][last] != Endpoint::Arrow {
                        continue;
                    }
                    if !pag.is_adjacent(prev, c) {
                        // Found discriminating path <prev, ..., a, b, c>!
                        let a_node = rev_path[2];
                        if sepset_contains(sepset, prev, c, b) {
                            pag.adj[c][b] = Endpoint::Tail;
                            pag.adj[b][c] = Endpoint::Arrow;
                        } else {
                            pag.adj[b][a_node] = Endpoint::Arrow;
                            pag.adj[a_node][b] = Endpoint::Arrow;
                            pag.adj[b][c] = Endpoint::Arrow;
                            pag.adj[c][b] = Endpoint::Arrow;
                        }
                        return true;
                    }
                    // Otherwise prev can continue the path if prev -> c and last *-> prev (Wait: prev must be collider too!).
                    if pag.adj[last][prev] == Endpoint::Arrow
                        && pag.adj[prev][c] == Endpoint::Arrow
                        && pag.adj[c][prev] == Endpoint::Tail
                        && rev_path.len() < d
                    {
                        let mut next_path = rev_path.clone();
                        next_path.push(prev);
                        stack.push((next_path, prev));
                    }
                }
            }
        }
    }
    false
}

/// Fast Causal Inference (FCI) algorithm with Possible-D-Sep pruning and Zhang (2008) R0–R10
/// orientation rules, emitting a [`Pag`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FciAlgorithm;

impl FciAlgorithm {
    /// Create a fluent [`FciConfigBuilder`].
    #[must_use]
    pub fn builder() -> FciConfigBuilder {
        FciConfigBuilder::default()
    }

    /// Run FCI causal discovery on data matrix `x` ($n \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or CI test failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        node_names: Option<&[String]>,
        config: &FciConfig,
    ) -> SoResult<DiscoveryResult> {
        config.validate()?;
        let n = x.nrows();
        let d = x.ncols();
        if n < 4 || d < 2 {
            return Err(SoError::InsufficientObservations {
                context: "FciAlgorithm::fit".to_owned(),
                required: 4,
                actual: n,
            });
        }
        validate_finite_mat("FciAlgorithm::fit x", x)?;
        let names = default_node_names(d, node_names)?;

        let x_work = if config.standardize_inputs {
            Some(zscore_matrix(x))
        } else {
            None
        };
        let x_eff = x_work.as_ref().map_or(x, Mat::as_ref);

        let mut oracle = CiOracle::new(x_eff, config.ci_test)?;
        let (skel, mut sepset) =
            stable_pc_skeleton(d, config.alpha, config.max_cond_set, &mut oracle)?;

        // Initial PAG with all o-o and R0 unshielded colliders for PDS calculation.
        let mut pag = Pag::new(names.clone());
        for i in 0..d {
            for j in (i + 1)..d {
                if skel[i][j] {
                    pag.adj[i][j] = Endpoint::Circle;
                    pag.adj[j][i] = Endpoint::Circle;
                }
            }
        }
        apply_fci_r0(&mut pag, &sepset);

        // Possible-D-Sep edge pruning.
        let max_pds_l = config.max_cond_set.unwrap_or(d.saturating_sub(2));
        let mut surviving = skel;
        for i in 0..d {
            for j in (i + 1)..d {
                if !surviving[i][j] {
                    continue;
                }
                let pds_ij = possible_d_sep(&pag, i, j);
                let pds_ji = possible_d_sep(&pag, j, i);
                let mut pruned = false;
                for pds in [&pds_ij, &pds_ji] {
                    let cap = pds.len().min(max_pds_l);
                    for l in 1..=cap {
                        for cond in subsets_of_size(pds, l) {
                            let pval = oracle.p_value(i, j, &cond)?;
                            if pval > config.alpha {
                                surviving[i][j] = false;
                                surviving[j][i] = false;
                                sepset.insert((i, j), cond);
                                pruned = true;
                                break;
                            }
                        }
                        if pruned {
                            break;
                        }
                    }
                    if pruned {
                        break;
                    }
                }
            }
        }

        // Reset surviving edges to o-o, re-apply R0, then iterate Zhang R1-R10 to fixed point.
        pag = Pag::new(names);
        for i in 0..d {
            for j in (i + 1)..d {
                if surviving[i][j] {
                    pag.adj[i][j] = Endpoint::Circle;
                    pag.adj[j][i] = Endpoint::Circle;
                }
            }
        }
        apply_fci_r0(&mut pag, &sepset);

        loop {
            let mut changed = false;

            // R1: a *-> b o-* c, a !~ c => b -> c
            for b in 0..d {
                for c in 0..d {
                    if b == c || !pag.is_adjacent(b, c) || pag.adj[c][b] != Endpoint::Circle {
                        continue;
                    }
                    let has_a = (0..d).any(|a| {
                        a != b
                            && a != c
                            && pag.adj[a][b] == Endpoint::Arrow
                            && !pag.is_adjacent(a, c)
                    });
                    if has_a {
                        pag.adj[c][b] = Endpoint::Tail;
                        pag.adj[b][c] = Endpoint::Arrow;
                        changed = true;
                    }
                }
            }

            // R2: (a -> b *-> c OR a *-> b -> c) and a *-o c => a *-> c
            for a in 0..d {
                for c in 0..d {
                    if a == c || pag.adj[a][c] != Endpoint::Circle {
                        continue;
                    }
                    let cond = (0..d).any(|b| {
                        b != a
                            && b != c
                            && ((pag.adj[a][b] == Endpoint::Arrow
                                && pag.adj[b][a] == Endpoint::Tail
                                && pag.adj[b][c] == Endpoint::Arrow)
                                || (pag.adj[a][b] == Endpoint::Arrow
                                    && pag.adj[b][c] == Endpoint::Arrow
                                    && pag.adj[c][b] == Endpoint::Tail))
                    });
                    if cond {
                        pag.adj[a][c] = Endpoint::Arrow;
                        changed = true;
                    }
                }
            }

            // R3: a *-> b <-* c, a *-o d o-* c, a !~ c, d *-o b => d *-> b
            for d_node in 0..d {
                for b in 0..d {
                    if d_node == b || pag.adj[d_node][b] != Endpoint::Circle {
                        continue;
                    }
                    let mut fire = false;
                    for a in 0..d {
                        if a == d_node
                            || a == b
                            || pag.adj[a][b] != Endpoint::Arrow
                            || pag.adj[a][d_node] != Endpoint::Circle
                        {
                            continue;
                        }
                        for c in (a + 1)..d {
                            if c == d_node || c == b || pag.is_adjacent(a, c) {
                                continue;
                            }
                            if pag.adj[c][b] == Endpoint::Arrow
                                && pag.adj[c][d_node] == Endpoint::Circle
                            {
                                fire = true;
                                break;
                            }
                        }
                        if fire {
                            break;
                        }
                    }
                    if fire {
                        pag.adj[d_node][b] = Endpoint::Arrow;
                        changed = true;
                    }
                }
            }

            // R4: Discriminating paths
            if apply_fci_r4(&mut pag, &sepset) {
                changed = true;
            }

            // R5: a o-o b with uncovered o-o path <a, g1, ..., gk, b> (k >= 2, a !~ gk, b !~ g1)
            for a in 0..d {
                for b in (a + 1)..d {
                    if pag.adj[a][b] != Endpoint::Circle || pag.adj[b][a] != Endpoint::Circle {
                        continue;
                    }
                    if let Some(path) = find_uncovered_path(
                        &pag,
                        a,
                        b,
                        2,
                        |p, u, v| {
                            p.adj[u][v] == Endpoint::Circle && p.adj[v][u] == Endpoint::Circle
                        },
                        true,
                    ) {
                        let k = path.len();
                        if !pag.is_adjacent(a, path[k - 2]) {
                            pag.adj[a][b] = Endpoint::Tail;
                            pag.adj[b][a] = Endpoint::Tail;
                            for w in path.windows(2) {
                                pag.adj[w[0]][w[1]] = Endpoint::Tail;
                                pag.adj[w[1]][w[0]] = Endpoint::Tail;
                            }
                            changed = true;
                        }
                    }
                }
            }

            // R6: a - b o-* c => b -* c
            for b in 0..d {
                for c in 0..d {
                    if b == c || !pag.is_adjacent(b, c) || pag.adj[c][b] != Endpoint::Circle {
                        continue;
                    }
                    let has_tail_edge = (0..d).any(|a| {
                        a != b
                            && a != c
                            && pag.adj[a][b] == Endpoint::Tail
                            && pag.adj[b][a] == Endpoint::Tail
                    });
                    if has_tail_edge {
                        pag.adj[c][b] = Endpoint::Tail;
                        changed = true;
                    }
                }
            }

            // R7: a -o b o-* c, a !~ c => b -* c
            for b in 0..d {
                for c in 0..d {
                    if b == c || !pag.is_adjacent(b, c) || pag.adj[c][b] != Endpoint::Circle {
                        continue;
                    }
                    let has_a = (0..d).any(|a| {
                        a != b
                            && a != c
                            && pag.adj[b][a] == Endpoint::Tail
                            && pag.adj[a][b] == Endpoint::Circle
                            && !pag.is_adjacent(a, c)
                    });
                    if has_a {
                        pag.adj[c][b] = Endpoint::Tail;
                        changed = true;
                    }
                }
            }

            // R8: (a -> b -> c OR a -o b -> c) and a o-> c => a -> c
            for a in 0..d {
                for c in 0..d {
                    if a == c
                        || !(pag.adj[a][c] == Endpoint::Arrow && pag.adj[c][a] == Endpoint::Circle)
                    {
                        continue;
                    }
                    let has_b = (0..d).any(|b| {
                        b != a
                            && b != c
                            && pag.adj[b][c] == Endpoint::Arrow
                            && pag.adj[c][b] == Endpoint::Tail
                            && pag.adj[b][a] == Endpoint::Tail
                            && (pag.adj[a][b] == Endpoint::Arrow
                                || pag.adj[a][b] == Endpoint::Circle)
                    });
                    if has_b {
                        pag.adj[c][a] = Endpoint::Tail;
                        changed = true;
                    }
                }
            }

            // R9: a o-> c and uncovered PD path <a, b, ..., c> with b !~ c => a -> c
            for a in 0..d {
                for c in 0..d {
                    if a == c
                        || !(pag.adj[a][c] == Endpoint::Arrow && pag.adj[c][a] == Endpoint::Circle)
                    {
                        continue;
                    }
                    if find_uncovered_path(&pag, a, c, 2, is_potentially_directed_step, true)
                        .is_some()
                    {
                        pag.adj[c][a] = Endpoint::Tail;
                        changed = true;
                    }
                }
            }

            // R10: a o-> c, b -> c <- d_node, uncovered PD paths a ~> b (first u1) & a ~> d_node (first u2), u1 != u2, u1 !~ u2 => a -> c
            for a in 0..d {
                for c in 0..d {
                    if a == c
                        || !(pag.adj[a][c] == Endpoint::Arrow && pag.adj[c][a] == Endpoint::Circle)
                    {
                        continue;
                    }
                    let parents_c: Vec<usize> = (0..d)
                        .filter(|&p| {
                            p != a
                                && p != c
                                && pag.adj[p][c] == Endpoint::Arrow
                                && pag.adj[c][p] == Endpoint::Tail
                        })
                        .collect();
                    let mut fire = false;
                    for idx1 in 0..parents_c.len() {
                        let b = parents_c[idx1];
                        let Some(p1) =
                            find_uncovered_path(&pag, a, b, 0, is_potentially_directed_step, false)
                        else {
                            continue;
                        };
                        let u1 = p1[1];
                        for &dn in parents_c.iter().skip(idx1 + 1) {
                            let Some(p2) = find_uncovered_path(
                                &pag,
                                a,
                                dn,
                                0,
                                is_potentially_directed_step,
                                false,
                            ) else {
                                continue;
                            };
                            let u2 = p2[1];
                            if u1 != u2 && !pag.is_adjacent(u1, u2) {
                                fire = true;
                                break;
                            }
                        }
                        if fire {
                            break;
                        }
                    }
                    if fire {
                        pag.adj[c][a] = Endpoint::Tail;
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        let dir_bin = pag.to_directed_binary();
        let vs = varsortability(x_eff, &dir_bin)?;
        Ok(DiscoveryResult {
            algorithm: "fci".to_owned(),
            graph: DiscoveryGraph::Pag(pag),
            weights: None,
            causal_order: None,
            varsortability: vs,
            standardize_inputs: config.standardize_inputs,
            n_obs: n,
            n_vars: d,
            n_ci_tests: oracle.n_tests,
            score: None,
        })
    }
}

// ============================================================================
// 6. GesAlgorithm — Chickering (2002) Greedy Equivalence Search -> Cpdag
// ============================================================================

/// Local decomposable score for [`GesAlgorithm`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GesScore {
    /// Gaussian BIC score $S_{\text{BIC}}(j, P) = -\frac{n}{2}(1 + \ln \hat{\sigma}^2_{j\mid P}) - \lambda(|P| + 1)\ln n$
    /// (default `penalty_discount = 0.5`).
    Bic {
        /// Penalty multiplier $\lambda_{\text{bic}} > 0$ (canonical BIC = `0.5`).
        penalty_discount: f64,
    },
    /// Discrete Dirichlet-multinomial BDeu score with equivalent sample size `ess > 0`.
    Bdeu {
        /// Equivalent sample size (default `10.0`).
        ess: f64,
    },
}

impl Default for GesScore {
    fn default() -> Self {
        Self::Bic {
            penalty_discount: 0.5,
        }
    }
}

/// Configuration for [`GesAlgorithm`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GesConfig {
    /// Local decomposable score (`Bic` or `Bdeu`).
    pub score: GesScore,
    /// Optional maximum in-degree per node (`None` = unconstrained).
    pub max_parents: Option<usize>,
    /// Standardize inputs before running GES (default `false`).
    pub standardize_inputs: bool,
}

impl GesConfig {
    /// Create a fluent [`GesConfigBuilder`].
    #[must_use]
    pub fn builder() -> GesConfigBuilder {
        GesConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        match self.score {
            GesScore::Bic { penalty_discount } => {
                validate_positive("GesScore::Bic::penalty_discount", penalty_discount)
            }
            GesScore::Bdeu { ess } => validate_positive("GesScore::Bdeu::ess", ess),
        }
    }
}

/// Fluent [`ConfigBuilder`] for [`GesConfig`].
#[derive(Debug, Clone, Default)]
pub struct GesConfigBuilder {
    config: GesConfig,
}

impl GesConfigBuilder {
    /// Set decomposable score (`Bic` or `Bdeu`).
    #[must_use]
    pub fn with_score(mut self, score: GesScore) -> Self {
        self.config.score = score;
        self
    }

    /// Set optional maximum parent set size.
    #[must_use]
    pub fn with_max_parents(mut self, max_parents: Option<usize>) -> Self {
        self.config.max_parents = max_parents;
        self
    }

    /// Set whether to standardize inputs before GES.
    #[must_use]
    pub fn with_standardize_inputs(mut self, standardize_inputs: bool) -> Self {
        self.config.standardize_inputs = standardize_inputs;
        self
    }
}

impl ConfigBuilder for GesConfigBuilder {
    type Config = GesConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

struct GesScorer<'a> {
    raw: MatRef<'a, f64>,
    mle_cov: Option<Mat<f64>>,
    score: GesScore,
    cache: BTreeMap<(usize, Vec<usize>), f64>,
}

impl<'a> GesScorer<'a> {
    fn new(x: MatRef<'a, f64>, score: GesScore) -> SoResult<Self> {
        let mle_cov = match score {
            GesScore::Bic { .. } => Some(sample_covariance(x, 0)?),
            GesScore::Bdeu { .. } => None,
        };
        Ok(Self {
            raw: x,
            mle_cov,
            score,
            cache: BTreeMap::new(),
        })
    }

    fn local_score(&mut self, node: usize, parents: &[usize]) -> SoResult<f64> {
        let mut p_sorted = parents.to_vec();
        p_sorted.sort_unstable();
        p_sorted.dedup();
        if let Some(&val) = self.cache.get(&(node, p_sorted.clone())) {
            return Ok(val);
        }
        let n = self.raw.nrows();
        let nf = n as f64;
        let val = match self.score {
            GesScore::Bic { penalty_discount } => {
                let Some(ref cov) = self.mle_cov else {
                    return Err(SoError::InvalidInput("missing MLE cov".to_owned()));
                };
                let k = p_sorted.len();
                let sigma2 = if k == 0 {
                    cov[(node, node)]
                } else {
                    let s_pp = Mat::from_fn(k, k, |r, c| cov[(p_sorted[r], p_sorted[c])]);
                    let s_pj: Vec<f64> = p_sorted.iter().map(|&p| cov[(p, node)]).collect();
                    let sol = match CholeskySolver::factor(s_pp.as_ref()) {
                        Ok(chol) => col_to_vec(chol.solve(col_ref_from_slice(&s_pj))?.as_ref()),
                        Err(_) => {
                            let qr = ColPivQrSolver::factor(s_pp.as_ref(), None)?;
                            col_to_vec(qr.solve_ls(col_ref_from_slice(&s_pj))?.as_ref())
                        }
                    };
                    let mut quad = 0.0_f64;
                    for r in 0..k {
                        quad += s_pj[r] * sol[r];
                    }
                    cov[(node, node)] - quad
                };
                let s2_clamped = sigma2.max(f64::EPSILON);
                -0.5 * nf * (1.0 + s2_clamped.ln()) - penalty_discount * ((k + 1) as f64) * nf.ln()
            }
            GesScore::Bdeu { ess } => {
                let mut distinct_j = BTreeSet::new();
                let mut distinct_p: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); p_sorted.len()];
                let mut counts: BTreeMap<Vec<i64>, BTreeMap<i64, usize>> = BTreeMap::new();
                for i in 0..n {
                    let vj = self.raw[(i, node)].round() as i64;
                    distinct_j.insert(vj);
                    let mut key = Vec::with_capacity(p_sorted.len());
                    for (idx, &p) in p_sorted.iter().enumerate() {
                        let vp = self.raw[(i, p)].round() as i64;
                        distinct_p[idx].insert(vp);
                        key.push(vp);
                    }
                    *counts.entry(key).or_default().entry(vj).or_insert(0) += 1;
                }
                let r_j = distinct_j.len().max(2) as f64;
                let mut q_total = 1.0_f64;
                for s in &distinct_p {
                    q_total *= s.len().max(1) as f64;
                }
                let alpha_q = ess / q_total;
                let alpha_qk = alpha_q / r_j;
                let mut score = 0.0_f64;
                for inner in counts.values() {
                    let n_q: usize = inner.values().sum();
                    score += lgamma(alpha_q) - lgamma(alpha_q + n_q as f64);
                    for &n_qk in inner.values() {
                        score += lgamma(alpha_qk + n_qk as f64) - lgamma(alpha_qk);
                    }
                }
                score
            }
        };
        self.cache.insert((node, p_sorted), val);
        Ok(val)
    }
}

fn is_clique_in_cpdag(g: &Cpdag, nodes: &[usize]) -> bool {
    for a in 0..nodes.len() {
        for b in (a + 1)..nodes.len() {
            if !g.is_adjacent(nodes[a], nodes[b]) {
                return false;
            }
        }
    }
    true
}

/// Return `true` iff every semi-directed path from `src` to `dst` in `g` passes through `blocked`.
fn blocks_all_semidirected_paths(
    g: &Cpdag,
    src: usize,
    dst: usize,
    blocked: &BTreeSet<usize>,
) -> bool {
    let d = g.n_nodes();
    let mut visited = vec![false; d];
    let mut queue = VecDeque::new();
    visited[src] = true;
    queue.push_back(src);
    while let Some(u) = queue.pop_front() {
        for (v, is_visited) in visited.iter_mut().enumerate() {
            if *is_visited || blocked.contains(&v) {
                continue;
            }
            if g.is_directed(u, v) || g.is_undirected(u, v) {
                if v == dst {
                    return false;
                }
                *is_visited = true;
                queue.push_back(v);
            }
        }
    }
    true
}

/// Dor & Tarsi (1992) PDAG-to-DAG consistent extension.
fn pdag_to_dag(g: &Cpdag) -> Option<Cpdag> {
    let d = g.n_nodes();
    let mut dag = Cpdag::new(g.nodes.clone());
    for (u, v) in g.directed_edges() {
        dag.set_directed(u, v);
    }

    let mut remaining: BTreeSet<usize> = (0..d).collect();
    let mut cur = g.clone();
    while !remaining.is_empty() {
        let mut sink = None;
        for &x in &remaining {
            // No outgoing directed edge within remaining.
            let has_out = remaining.iter().any(|&y| y != x && cur.is_directed(x, y));
            if has_out {
                continue;
            }
            // Every undirected neighbor y of x must be adjacent to every other neighbor z of x in remaining.
            let undir_nbrs: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|&y| y != x && cur.is_undirected(x, y))
                .collect();
            let all_nbrs: Vec<usize> = remaining
                .iter()
                .copied()
                .filter(|&z| z != x && cur.is_adjacent(x, z))
                .collect();
            let clique_ok = undir_nbrs
                .iter()
                .all(|&y| all_nbrs.iter().all(|&z| z == y || cur.is_adjacent(y, z)));
            if clique_ok {
                sink = Some((x, undir_nbrs));
                break;
            }
        }
        let (x, undir_nbrs) = sink?;
        for y in undir_nbrs {
            dag.set_directed(y, x);
        }
        for &z in &remaining {
            if z != x {
                cur.remove_edge(x, z);
            }
        }
        remaining.remove(&x);
    }
    Some(dag)
}

/// Chickering (1995) `dag2cpdag`: convert a DAG into its canonical Markov equivalence class CPDAG.
fn dag_to_cpdag(dag: &Cpdag) -> Cpdag {
    let d = dag.n_nodes();
    // Topological ordering of DAG.
    let mut in_deg = vec![0usize; d];
    for i in 0..d {
        for (j, deg) in in_deg.iter_mut().enumerate() {
            if dag.is_directed(i, j) {
                *deg += 1;
            }
        }
    }
    let mut q: VecDeque<usize> = (0..d).filter(|&i| in_deg[i] == 0).collect();
    let mut topo = Vec::with_capacity(d);
    while let Some(u) = q.pop_front() {
        topo.push(u);
        for (v, deg) in in_deg.iter_mut().enumerate() {
            if dag.is_directed(u, v) {
                *deg -= 1;
                if *deg == 0 {
                    q.push_back(v);
                }
            }
        }
    }
    let mut topo_pos = vec![0usize; d];
    for (pos, &u) in topo.iter().enumerate() {
        topo_pos[u] = pos;
    }

    // Order edges: ascending in topo_pos[y], descending in topo_pos[x].
    let mut edges: Vec<(usize, usize)> = dag.directed_edges();
    edges.sort_by(|&(x1, y1), &(x2, y2)| {
        topo_pos[y1]
            .cmp(&topo_pos[y2])
            .then_with(|| topo_pos[x2].cmp(&topo_pos[x1]))
    });

    // State: 0 = unknown, 1 = compelled, 2 = reversible.
    let mut state: BTreeMap<(usize, usize), u8> = edges.iter().map(|&e| (e, 0u8)).collect();

    loop {
        let next_unknown = edges.iter().copied().find(|e| state[e] == 0);
        let Some((x, y)) = next_unknown else {
            break;
        };

        let mut labelled_compelled = false;
        let compelled_into_x: Vec<usize> = (0..d)
            .filter(|&w| state.get(&(w, x)).copied() == Some(1))
            .collect();
        for w in compelled_into_x {
            if !dag.is_directed(w, y) {
                // Label (x, y) and every edge (z, y) into y as compelled.
                for z in 0..d {
                    if dag.is_directed(z, y) {
                        state.insert((z, y), 1);
                    }
                }
                labelled_compelled = true;
                break;
            } else {
                state.insert((w, y), 1);
            }
        }
        if labelled_compelled {
            continue;
        }

        // Check if there exists z != x with z -> y and z not a parent of x.
        let has_unshared_parent =
            (0..d).any(|z| z != x && dag.is_directed(z, y) && !dag.is_directed(z, x));
        let mark = if has_unshared_parent { 1u8 } else { 2u8 };
        state.insert((x, y), mark);
        for z in 0..d {
            if dag.is_directed(z, y) && state.get(&(z, y)).copied() == Some(0) {
                state.insert((z, y), mark);
            }
        }
    }

    let mut cpdag = Cpdag::new(dag.nodes.clone());
    for ((x, y), st) in state {
        if st == 1 {
            cpdag.set_directed(x, y);
        } else {
            cpdag.set_undirected(x, y);
        }
    }
    cpdag
}

/// Chickering (2002) Greedy Equivalence Search (GES) emitting a [`Cpdag`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GesAlgorithm;

impl GesAlgorithm {
    /// Create a fluent [`GesConfigBuilder`].
    #[must_use]
    pub fn builder() -> GesConfigBuilder {
        GesConfigBuilder::default()
    }

    /// Run forward and backward Greedy Equivalence Search on data matrix `x` ($n \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or scoring failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        node_names: Option<&[String]>,
        config: &GesConfig,
    ) -> SoResult<DiscoveryResult> {
        config.validate()?;
        let n = x.nrows();
        let d = x.ncols();
        if n < 4 || d < 2 {
            return Err(SoError::InsufficientObservations {
                context: "GesAlgorithm::fit".to_owned(),
                required: 4,
                actual: n,
            });
        }
        validate_finite_mat("GesAlgorithm::fit x", x)?;
        let names = default_node_names(d, node_names)?;

        let x_work = if config.standardize_inputs {
            Some(zscore_matrix(x))
        } else {
            None
        };
        let x_eff = x_work.as_ref().map_or(x, Mat::as_ref);

        let mut scorer = GesScorer::new(x_eff, config.score)?;
        let mut cpdag = Cpdag::new(names);
        let max_pa = config.max_parents.unwrap_or(d);

        // Forward phase: Insert(i, j, T)
        loop {
            let mut best_gain = 1e-10_f64;
            let mut best_move: Option<(usize, usize, Vec<usize>)> = None;

            for j in 0..d {
                let pa_j: Vec<usize> = (0..d).filter(|&u| cpdag.is_directed(u, j)).collect();
                let n_j: Vec<usize> = (0..d).filter(|&u| cpdag.is_undirected(u, j)).collect();
                for i in 0..d {
                    if i == j || cpdag.is_adjacent(i, j) {
                        continue;
                    }
                    let n_ij: Vec<usize> = n_j
                        .iter()
                        .copied()
                        .filter(|&u| cpdag.is_adjacent(i, u))
                        .collect();
                    let cand_t: Vec<usize> = n_j
                        .iter()
                        .copied()
                        .filter(|&u| !cpdag.is_adjacent(i, u))
                        .collect();

                    let t_cap = cand_t.len().min(4);
                    for t_size in 0..=t_cap {
                        for t_set in subsets_of_size(&cand_t, t_size) {
                            let mut na_union_t = n_ij.clone();
                            na_union_t.extend_from_slice(&t_set);
                            if pa_j.len() + na_union_t.len() + 1 > max_pa {
                                continue;
                            }
                            if !is_clique_in_cpdag(&cpdag, &na_union_t) {
                                continue;
                            }
                            let blocked: BTreeSet<usize> = na_union_t.iter().copied().collect();
                            if !blocks_all_semidirected_paths(&cpdag, j, i, &blocked) {
                                continue;
                            }
                            let mut base_pa = pa_j.clone();
                            base_pa.extend_from_slice(&na_union_t);
                            let mut new_pa = base_pa.clone();
                            new_pa.push(i);
                            let gain = scorer.local_score(j, &new_pa)?
                                - scorer.local_score(j, &base_pa)?;
                            if gain > best_gain {
                                best_gain = gain;
                                best_move = Some((i, j, t_set));
                            }
                        }
                    }
                }
            }

            let Some((i, j, t_set)) = best_move else {
                break;
            };
            let mut next = cpdag.clone();
            next.set_directed(i, j);
            for t_node in t_set {
                next.set_directed(t_node, j);
            }
            if let Some(dag) = pdag_to_dag(&next) {
                cpdag = dag_to_cpdag(&dag);
            } else {
                break;
            }
        }

        // Backward phase: Delete(i, j, H)
        loop {
            let mut best_gain = 1e-10_f64;
            let mut best_move: Option<(usize, usize, Vec<usize>)> = None;

            for j in 0..d {
                let pa_j: Vec<usize> = (0..d).filter(|&u| cpdag.is_directed(u, j)).collect();
                let n_j: Vec<usize> = (0..d).filter(|&u| cpdag.is_undirected(u, j)).collect();
                for i in 0..d {
                    if i == j || !(cpdag.is_directed(i, j) || cpdag.is_undirected(i, j)) {
                        continue;
                    }
                    let n_ij: Vec<usize> = n_j
                        .iter()
                        .copied()
                        .filter(|&u| cpdag.is_adjacent(i, u))
                        .collect();
                    let h_cap = n_ij.len().min(4);
                    for h_size in 0..=h_cap {
                        for h_set in subsets_of_size(&n_ij, h_size) {
                            let rem: Vec<usize> = n_ij
                                .iter()
                                .copied()
                                .filter(|u| !h_set.contains(u))
                                .collect();
                            if !is_clique_in_cpdag(&cpdag, &rem) {
                                continue;
                            }
                            let mut with_i = pa_j.clone();
                            with_i.extend_from_slice(&rem);
                            if !with_i.contains(&i) {
                                with_i.push(i);
                            }
                            let without_i: Vec<usize> =
                                with_i.iter().copied().filter(|&u| u != i).collect();
                            let gain = scorer.local_score(j, &without_i)?
                                - scorer.local_score(j, &with_i)?;
                            if gain > best_gain {
                                best_gain = gain;
                                best_move = Some((i, j, h_set));
                            }
                        }
                    }
                }
            }

            let Some((i, j, h_set)) = best_move else {
                break;
            };
            let mut next = cpdag.clone();
            next.remove_edge(i, j);
            for h_node in h_set {
                next.set_directed(j, h_node);
                if next.is_undirected(i, h_node) {
                    next.set_directed(i, h_node);
                }
            }
            if let Some(dag) = pdag_to_dag(&next) {
                cpdag = dag_to_cpdag(&dag);
            } else {
                break;
            }
        }

        let mut total_score = 0.0_f64;
        if let Some(dag) = pdag_to_dag(&cpdag) {
            for j in 0..d {
                let pa: Vec<usize> = (0..d).filter(|&u| dag.is_directed(u, j)).collect();
                total_score += scorer.local_score(j, &pa)?;
            }
        }

        let dir_bin = cpdag.to_directed_binary();
        let vs = varsortability(x_eff, &dir_bin)?;
        Ok(DiscoveryResult {
            algorithm: "ges".to_owned(),
            graph: DiscoveryGraph::Cpdag(cpdag),
            weights: None,
            causal_order: None,
            varsortability: vs,
            standardize_inputs: config.standardize_inputs,
            n_obs: n,
            n_vars: d,
            n_ci_tests: 0,
            score: Some(total_score),
        })
    }
}

// ============================================================================
// 7. DirectLingam — Shimizu et al. (2011) + Hyvärinen–Smith pwling + Adaptive Lasso
// ============================================================================

/// Configuration for [`DirectLingam`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectLingamConfig {
    /// Edge-weight threshold below which pruned coefficients are zeroed (default `1e-4`).
    pub weight_threshold: f64,
    /// Number of $\lambda$ grid points for BIC Adaptive Lasso pruning (default `25`).
    pub n_lambdas: usize,
    /// Standardize inputs prior to weight estimation (default `false`; causal ordering always
    /// standardizes residuals internally per Shimizu et al. 2011).
    pub standardize_inputs: bool,
}

impl Default for DirectLingamConfig {
    fn default() -> Self {
        Self {
            weight_threshold: 1e-4,
            n_lambdas: 25,
            standardize_inputs: false,
        }
    }
}

impl DirectLingamConfig {
    /// Create a fluent [`DirectLingamConfigBuilder`].
    #[must_use]
    pub fn builder() -> DirectLingamConfigBuilder {
        DirectLingamConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        validate_non_negative(
            "DirectLingamConfig::weight_threshold",
            self.weight_threshold,
        )?;
        if self.n_lambdas < 2 {
            return Err(SoError::InvalidInput(format!(
                "DirectLingamConfig::n_lambdas must be >= 2, got {}",
                self.n_lambdas
            )));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DirectLingamConfig`].
#[derive(Debug, Clone, Default)]
pub struct DirectLingamConfigBuilder {
    config: DirectLingamConfig,
}

impl DirectLingamConfigBuilder {
    /// Set edge weight pruning threshold.
    #[must_use]
    pub fn with_weight_threshold(mut self, weight_threshold: f64) -> Self {
        self.config.weight_threshold = weight_threshold;
        self
    }

    /// Set number of $\lambda$ path points for Adaptive Lasso BIC selection.
    #[must_use]
    pub fn with_n_lambdas(mut self, n_lambdas: usize) -> Self {
        self.config.n_lambdas = n_lambdas;
        self
    }

    /// Set whether to standardize inputs prior to final weight estimation.
    #[must_use]
    pub fn with_standardize_inputs(mut self, standardize_inputs: bool) -> Self {
        self.config.standardize_inputs = standardize_inputs;
        self
    }
}

impl ConfigBuilder for DirectLingamConfigBuilder {
    type Config = DirectLingamConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Hyvärinen (1998) maximum-entropy negentropy approximation for standardized zero-mean unit-var $u$.
fn approx_entropy(u: &[f64]) -> f64 {
    let n = u.len();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let mut sum_lc = 0.0_f64;
    let mut sum_ue = 0.0_f64;
    for &ui in u {
        let au = ui.abs();
        let lc = au + (-2.0 * au).exp().ln_1p() - LN_2;
        sum_lc += lc;
        sum_ue += ui * (-0.5 * ui * ui).exp();
    }
    let e_lc = sum_lc / nf;
    let e_ue = sum_ue / nf;
    let k1 = 79.047_f64;
    let k2 = 7.4129_f64;
    let gamma_const = 0.37457_f64;
    0.5 * (1.0 + (2.0 * PI).ln()) - k1 * (e_lc - gamma_const).powi(2) - k2 * e_ue * e_ue
}

fn standardize_slice(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    if n == 0 {
        return Vec::new();
    }
    let nf = n as f64;
    let mean = v.iter().sum::<f64>() / nf;
    let var = v
        .iter()
        .map(|&vi| {
            let d = vi - mean;
            d * d
        })
        .sum::<f64>()
        / nf;
    let sd = var.max(0.0).sqrt();
    if sd <= 1e-15 {
        vec![0.0_f64; n]
    } else {
        v.iter().map(|&vi| (vi - mean) / sd).collect()
    }
}

/// DirectLiNGAM linear non-Gaussian acyclic model discovery (Shimizu et al. 2011) with
/// Hyvärinen–Smith (2013) `pwling` causal ordering and BIC-selected Adaptive Lasso pruning.
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectLingam;

impl DirectLingam {
    /// Create a fluent [`DirectLingamConfigBuilder`].
    #[must_use]
    pub fn builder() -> DirectLingamConfigBuilder {
        DirectLingamConfigBuilder::default()
    }

    /// Run [`DirectLingam`] causal discovery on data matrix `x` ($n \times d$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or regression failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        node_names: Option<&[String]>,
        config: &DirectLingamConfig,
    ) -> SoResult<DiscoveryResult> {
        config.validate()?;
        let n = x.nrows();
        let d = x.ncols();
        if n < 4 || d < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DirectLingam::fit".to_owned(),
                required: 4,
                actual: n,
            });
        }
        validate_finite_mat("DirectLingam::fit x", x)?;
        let names = default_node_names(d, node_names)?;

        let x_work = if config.standardize_inputs {
            Some(zscore_matrix(x))
        } else {
            None
        };
        let x_eff = x_work.as_ref().map_or(x, Mat::as_ref);

        // Step 1: Causal ordering via pairwise likelihood ratio (pwling).
        let mut cols: Vec<Vec<f64>> = (0..d)
            .map(|j| (0..n).map(|i| x_eff[(i, j)]).collect())
            .collect();
        let mut remaining: Vec<usize> = (0..d).collect();
        let mut order: Vec<usize> = Vec::with_capacity(d);
        let nf = n as f64;

        while remaining.len() > 1 {
            let m_rem = remaining.len();
            let std_cols: Vec<Vec<f64>> = remaining
                .iter()
                .map(|&idx| standardize_slice(&cols[idx]))
                .collect();
            let h_vals: Vec<f64> = std_cols.iter().map(|c| approx_entropy(c)).collect();

            let mut best_pos = 0usize;
            let mut best_m = f64::NEG_INFINITY;
            for a in 0..m_rem {
                let mut m_score = 0.0_f64;
                for b in 0..m_rem {
                    if a == b {
                        continue;
                    }
                    let corr = std_cols[a]
                        .iter()
                        .zip(std_cols[b].iter())
                        .map(|(&xa, &xb)| xa * xb)
                        .sum::<f64>()
                        / nf;
                    let r_a_given_b: Vec<f64> = std_cols[a]
                        .iter()
                        .zip(std_cols[b].iter())
                        .map(|(&xa, &xb)| xa - corr * xb)
                        .collect();
                    let r_b_given_a: Vec<f64> = std_cols[b]
                        .iter()
                        .zip(std_cols[a].iter())
                        .map(|(&xb, &xa)| xb - corr * xa)
                        .collect();
                    let r_ab_std = standardize_slice(&r_a_given_b);
                    let r_ba_std = standardize_slice(&r_b_given_a);
                    let delta_i = (h_vals[b] + approx_entropy(&r_ab_std))
                        - (h_vals[a] + approx_entropy(&r_ba_std));
                    let neg_part = delta_i.min(0.0);
                    m_score -= neg_part * neg_part;
                }
                if m_score > best_m {
                    best_m = m_score;
                    best_pos = a;
                }
            }

            let root = remaining.remove(best_pos);
            order.push(root);

            // Regress remaining columns on root column (centered OLS).
            let r_mean = cols[root].iter().sum::<f64>() / nf;
            let r_var = cols[root]
                .iter()
                .map(|&v| {
                    let df = v - r_mean;
                    df * df
                })
                .sum::<f64>();
            if r_var > 1e-15 {
                let root_col = cols[root].clone();
                for &other in &remaining {
                    let o_mean = cols[other].iter().sum::<f64>() / nf;
                    let cov = root_col
                        .iter()
                        .zip(cols[other].iter())
                        .map(|(&rv, &ov)| (rv - r_mean) * (ov - o_mean))
                        .sum::<f64>();
                    let slope = cov / r_var;
                    for (ov, &rv) in cols[other].iter_mut().zip(root_col.iter()) {
                        *ov -= slope * (rv - r_mean);
                    }
                }
            }
        }
        if let Some(last) = remaining.pop() {
            order.push(last);
        }

        // Step 2: Prune lower-triangular adjacency via BIC-selected Adaptive Lasso.
        let mut w_mat = Mat::<f64>::zeros(d, d);
        let mut dag = Cpdag::new(names);

        for pos in 1..d {
            let target = order[pos];
            let preds = &order[..pos];
            let p_pred = preds.len();
            let x_pred = Mat::from_fn(n, p_pred, |i, c| x_eff[(i, preds[c])]);
            let y_tgt: Vec<f64> = (0..n).map(|i| x_eff[(i, target)]).collect();

            // OLS pilot for exact adaptive weights w_a = 1 / max(|beta_ols|, 1e-12).
            let x_ols = Mat::from_fn(
                n,
                p_pred + 1,
                |i, c| {
                    if c == 0 { 1.0 } else { x_pred[(i, c - 1)] }
                },
            );
            let qr = ColPivQrSolver::factor(x_ols.as_ref(), None)?;
            let beta_ols_full = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_tgt))?.as_ref());
            let penalty_factors: Vec<f64> = (0..p_pred)
                .map(|c| 1.0 / beta_ols_full[c + 1].abs().max(1e-12))
                .collect();

            let cd_cfg = CoordinateDescentConfig {
                alpha: 1.0,
                fit_intercept: true,
                non_negative: false,
                max_iter: 5_000,
                tol: 1e-8,
                penalty_factors: Some(penalty_factors),
            };
            let lam_max = compute_lambda_max(x_pred.as_ref(), &y_tgt, None, &cd_cfg)?;
            let chosen_coef = if lam_max <= 1e-15 {
                vec![0.0_f64; p_pred]
            } else {
                let lam_min = (lam_max * 1e-4).min(lam_max * 0.5).max(1e-12);
                let mut lambdas = log_lambda_grid(lam_min, lam_max, config.n_lambdas)?;
                if lambdas.len() >= 2 && lambdas[0] < lambdas[lambdas.len() - 1] {
                    lambdas.reverse();
                }
                let path =
                    solve_elastic_net_path(x_pred.as_ref(), &y_tgt, None, &lambdas, &cd_cfg)?;

                let mut best_bic = f64::INFINITY;
                let mut best_idx = 0usize;
                for (k_idx, (coef_k, &int_k)) in
                    path.coefs.iter().zip(path.intercepts.iter()).enumerate()
                {
                    let mut rss = 0.0_f64;
                    for (i, &yi) in y_tgt.iter().enumerate() {
                        let mut pred = int_k;
                        for (c, &bc) in coef_k.iter().enumerate() {
                            pred += x_pred[(i, c)] * bc;
                        }
                        let r = yi - pred;
                        rss += r * r;
                    }
                    let df_k = coef_k.iter().filter(|&&b| b.abs() > 1e-8).count() as f64;
                    let bic = nf * (rss / nf + 1e-15).ln() + df_k * nf.ln();
                    if bic < best_bic {
                        best_bic = bic;
                        best_idx = k_idx;
                    }
                }
                path.coefs[best_idx].clone()
            };

            for (c, &bc) in chosen_coef.iter().enumerate() {
                if bc.abs() >= config.weight_threshold {
                    let parent = preds[c];
                    w_mat[(parent, target)] = bc;
                    dag.set_directed(parent, target);
                }
            }
        }

        let dir_bin = dag.to_directed_binary();
        let vs = varsortability(x_eff, &dir_bin)?;
        Ok(DiscoveryResult {
            algorithm: "direct_lingam".to_owned(),
            graph: DiscoveryGraph::Dag(dag),
            weights: Some(w_mat),
            causal_order: Some(order),
            varsortability: vs,
            standardize_inputs: config.standardize_inputs,
            n_obs: n,
            n_vars: d,
            n_ci_tests: 0,
            score: None,
        })
    }
}

// ============================================================================
// 8. Dagma — Bello et al. (2022) Log-Det Central Path + Kotelyanskiĭ Check
// ============================================================================

/// Configuration for [`Dagma`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagmaConfig {
    /// $\ell_1$ sparsity penalty $\lambda_1 \ge 0$ (default `0.02`).
    pub lambda1: f64,
    /// Post-optimization edge-weight threshold (default `0.3`).
    pub w_threshold: f64,
    /// Central-path log-det domain parameters $s_t > 0$ (default `[1.0, 0.9, 0.8, 0.7, 0.7]`).
    pub s_schedule: Vec<f64>,
    /// Central-path objective multipliers $\mu_t > 0$ (default `[1.0, 0.1, 1e-2, 1e-3, 1e-4]`).
    pub mu_schedule: Vec<f64>,
    /// Maximum L-BFGS-B iterations per central-path stage (default `300`).
    pub max_iter_per_stage: usize,
    /// Standardize inputs before DAGMA (default `false`).
    pub standardize_inputs: bool,
}

impl Default for DagmaConfig {
    fn default() -> Self {
        Self {
            lambda1: 0.02,
            w_threshold: 0.3,
            s_schedule: vec![1.0, 0.9, 0.8, 0.7, 0.7],
            mu_schedule: vec![1.0, 0.1, 1e-2, 1e-3, 1e-4],
            max_iter_per_stage: 300,
            standardize_inputs: false,
        }
    }
}

impl DagmaConfig {
    /// Create a fluent [`DagmaConfigBuilder`].
    #[must_use]
    pub fn builder() -> DagmaConfigBuilder {
        DagmaConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        validate_non_negative("DagmaConfig::lambda1", self.lambda1)?;
        validate_non_negative("DagmaConfig::w_threshold", self.w_threshold)?;
        if self.s_schedule.is_empty() || self.s_schedule.len() != self.mu_schedule.len() {
            return Err(SoError::InvalidInput(
                "DagmaConfig: s_schedule and mu_schedule must be non-empty and equal length"
                    .to_owned(),
            ));
        }
        for &s in &self.s_schedule {
            validate_positive("DagmaConfig::s_schedule", s)?;
        }
        for &mu in &self.mu_schedule {
            validate_positive("DagmaConfig::mu_schedule", mu)?;
        }
        if self.max_iter_per_stage == 0 {
            return Err(SoError::InvalidInput(
                "DagmaConfig::max_iter_per_stage must be >= 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DagmaConfig`].
#[derive(Debug, Clone, Default)]
pub struct DagmaConfigBuilder {
    config: DagmaConfig,
}

impl DagmaConfigBuilder {
    /// Set $\ell_1$ penalty $\lambda_1 \ge 0$.
    #[must_use]
    pub fn with_lambda1(mut self, lambda1: f64) -> Self {
        self.config.lambda1 = lambda1;
        self
    }

    /// Set final weight pruning threshold.
    #[must_use]
    pub fn with_w_threshold(mut self, w_threshold: f64) -> Self {
        self.config.w_threshold = w_threshold;
        self
    }

    /// Set central-path $(s_t, \mu_t)$ schedule.
    #[must_use]
    pub fn with_schedule(mut self, s_schedule: Vec<f64>, mu_schedule: Vec<f64>) -> Self {
        self.config.s_schedule = s_schedule;
        self.config.mu_schedule = mu_schedule;
        self
    }

    /// Set max L-BFGS-B iterations per stage.
    #[must_use]
    pub fn with_max_iter_per_stage(mut self, max_iter: usize) -> Self {
        self.config.max_iter_per_stage = max_iter;
        self
    }

    /// Set whether to standardize inputs before DAGMA.
    #[must_use]
    pub fn with_standardize_inputs(mut self, standardize_inputs: bool) -> Self {
        self.config.standardize_inputs = standardize_inputs;
        self
    }
}

impl ConfigBuilder for DagmaConfigBuilder {
    type Config = DagmaConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Exact Kotelyanskiĭ $M$-matrix domain check via **unpivoted** LU factorization of
/// $M_s(W) = s I_d - W \circ W$.
///
/// Returns `Some((log_det, m_inv))` iff every unpivoted pivot $U_{kk} > 0$, or `None` when
/// $W \notin \mathbb{W}^s$ (i.e. $\rho(W \circ W) \ge s$).
fn unpivoted_lu_m_matrix(
    w: MatRef<'_, f64>,
    s: f64,
    need_inv: bool,
) -> Option<(f64, Option<Mat<f64>>)> {
    let d = w.nrows();
    let mut lu = Mat::from_fn(d, d, |i, j| {
        let diag = if i == j { s } else { 0.0 };
        diag - w[(i, j)] * w[(i, j)]
    });

    let mut log_det = 0.0_f64;
    for k in 0..d {
        let piv = lu[(k, k)];
        if !piv.is_finite() || piv <= 1e-14 {
            return None;
        }
        log_det += piv.ln();
        for i in (k + 1)..d {
            let factor = lu[(i, k)] / piv;
            if !factor.is_finite() {
                return None;
            }
            lu[(i, k)] = factor;
            for j in (k + 1)..d {
                lu[(i, j)] -= factor * lu[(k, j)];
            }
        }
    }

    if !need_inv {
        return Some((log_det, None));
    }

    // Invert M_s = L U via forward/back substitution on identity columns.
    let mut inv = Mat::<f64>::zeros(d, d);
    let mut y = vec![0.0_f64; d];
    let mut x = vec![0.0_f64; d];
    for col in 0..d {
        for i in 0..d {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for j in 0..i {
                sum -= lu[(i, j)] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..d).rev() {
            let mut sum = y[i];
            for j in (i + 1)..d {
                sum -= lu[(i, j)] * x[j];
            }
            x[i] = sum / lu[(i, i)];
        }
        for (i, &xi) in x.iter().enumerate() {
            if !xi.is_finite() {
                return None;
            }
            inv[(i, col)] = xi;
        }
    }

    Some((log_det, Some(inv)))
}

struct DagmaStageObjective<'a> {
    sigma: MatRef<'a, f64>,
    d: usize,
    mu: f64,
    s: f64,
    lambda1: f64,
    off_diag: Vec<(usize, usize)>,
}

impl DagmaStageObjective<'_> {
    fn unpack_w(&self, params: &[f64]) -> Mat<f64> {
        let m = self.off_diag.len();
        let mut w = Mat::<f64>::zeros(self.d, self.d);
        for (idx, &(i, j)) in self.off_diag.iter().enumerate() {
            w[(i, j)] = params[idx] - params[m + idx];
        }
        w
    }

    fn mse_loss(&self, w: MatRef<'_, f64>) -> SoResult<(f64, Mat<f64>)> {
        let d = self.d;
        let w_minus_i = Mat::from_fn(d, d, |i, j| w[(i, j)] - if i == j { 1.0 } else { 0.0 });
        let grad_q = mat_mul(self.sigma, w_minus_i.as_ref())?;
        let mut q = 0.0_f64;
        for i in 0..d {
            for j in 0..d {
                q += w_minus_i[(i, j)] * grad_q[(i, j)];
            }
        }
        Ok((0.5 * q, grad_q))
    }
}

impl ScalarObjective for DagmaStageObjective<'_> {
    fn value(&self, x: &[f64]) -> SoResult<f64> {
        let m = self.off_diag.len();
        let w = self.unpack_w(x);
        let Some((log_det, _)) = unpivoted_lu_m_matrix(w.as_ref(), self.s, false) else {
            return Ok(f64::INFINITY);
        };
        let (q_val, _) = self.mse_loss(w.as_ref())?;
        let l1: f64 = x[..(2 * m)].iter().sum();
        let h_val = -log_det + (self.d as f64) * self.s.ln();
        Ok(self.mu * (q_val + self.lambda1 * l1) + h_val)
    }
}

impl DiffObjective for DagmaStageObjective<'_> {
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let m = self.off_diag.len();
        let w = self.unpack_w(x);
        let Some((log_det, Some(m_inv))) = unpivoted_lu_m_matrix(w.as_ref(), self.s, true) else {
            for g in grad.iter_mut() {
                *g = 0.0;
            }
            return Ok(f64::INFINITY);
        };
        let (q_val, grad_q) = self.mse_loss(w.as_ref())?;
        let l1: f64 = x[..(2 * m)].iter().sum();
        let h_val = -log_det + (self.d as f64) * self.s.ln();

        for (idx, &(i, j)) in self.off_diag.iter().enumerate() {
            // grad_h(i, j) = 2 * (M_s^{-T})_{ij} * W_{ij} = 2 * (M_s^{-1})_{ji} * W_{ij}
            let grad_h_ij = 2.0 * m_inv[(j, i)] * w[(i, j)];
            let g_w = self.mu * grad_q[(i, j)] + grad_h_ij;
            grad[idx] = g_w + self.mu * self.lambda1;
            grad[m + idx] = -g_w + self.mu * self.lambda1;
        }
        Ok(self.mu * (q_val + self.lambda1 * l1) + h_val)
    }
}

/// Remove any tiny residual cycle edges after hard thresholding by dropping the weakest edge on
/// any detected cycle so the emitted DAG is guaranteed acyclic.
fn enforce_acyclic_dag(w: &mut Mat<f64>) {
    let d = w.nrows();
    loop {
        // Kahn's topological sort; if incomplete, find a cycle and remove its smallest |W_ij|.
        let mut in_deg = vec![0usize; d];
        for i in 0..d {
            for j in 0..d {
                if w[(i, j)] != 0.0 {
                    in_deg[j] += 1;
                }
            }
        }
        let mut q: VecDeque<usize> = (0..d).filter(|&i| in_deg[i] == 0).collect();
        let mut visited = vec![false; d];
        while let Some(u) = q.pop_front() {
            visited[u] = true;
            for v in 0..d {
                if w[(u, v)] != 0.0 {
                    in_deg[v] -= 1;
                    if in_deg[v] == 0 {
                        q.push_back(v);
                    }
                }
            }
        }
        let cyclic: Vec<usize> = (0..d).filter(|&i| !visited[i]).collect();
        if cyclic.is_empty() {
            break;
        }
        let mut min_edge = None;
        let mut min_abs = f64::INFINITY;
        for &u in &cyclic {
            for &v in &cyclic {
                let val = w[(u, v)].abs();
                if val > 0.0 && val < min_abs {
                    min_abs = val;
                    min_edge = Some((u, v));
                }
            }
        }
        if let Some((u, v)) = min_edge {
            w[(u, v)] = 0.0;
        } else {
            break;
        }
    }
}

/// DAGMA (Bello et al. 2022) continuous log-det acyclicity causal discovery solver.
#[derive(Debug, Clone, Copy, Default)]
pub struct Dagma;

impl Dagma {
    /// Create a fluent [`DagmaConfigBuilder`].
    #[must_use]
    pub fn builder() -> DagmaConfigBuilder {
        DagmaConfigBuilder::default()
    }

    /// Run [`Dagma`] central-path optimization on data matrix `x` ($n \times d$).
    ///
    /// Uses exact Kotelyanskiĭ unpivoted-LU $M$-matrix domain checks and strictly off-diagonal
    /// $2d(d-1)$ non-negative parameterization `(W+, W-)` via `so_optim::minimize_lbfgs_b`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or optimizer failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        node_names: Option<&[String]>,
        config: &DagmaConfig,
    ) -> SoResult<DiscoveryResult> {
        config.validate()?;
        let n = x.nrows();
        let d = x.ncols();
        if n < 4 || d < 2 {
            return Err(SoError::InsufficientObservations {
                context: "Dagma::fit".to_owned(),
                required: 4,
                actual: n,
            });
        }
        validate_finite_mat("Dagma::fit x", x)?;
        let names = default_node_names(d, node_names)?;

        let x_work = if config.standardize_inputs {
            Some(zscore_matrix(x))
        } else {
            None
        };
        let x_eff = x_work.as_ref().map_or(x, Mat::as_ref);
        let sigma = sample_covariance(x_eff, 0)?;

        // Strictly off-diagonal parameterization: 2 * d * (d - 1) variables (zero self-loops by construction).
        let mut off_diag = Vec::with_capacity(d * (d - 1));
        for i in 0..d {
            for j in 0..d {
                if i != j {
                    off_diag.push((i, j));
                }
            }
        }
        let m = off_diag.len();
        let bounds = Bounds::non_negative(2 * m);
        let mut params = vec![0.0_f64; 2 * m];

        let mut last_loss = 0.0_f64;
        for (&s, &mu) in config.s_schedule.iter().zip(config.mu_schedule.iter()) {
            let obj = DagmaStageObjective {
                sigma: sigma.as_ref(),
                d,
                mu,
                s,
                lambda1: config.lambda1,
                off_diag: off_diag.clone(),
            };

            // Ensure warm start lies strictly inside M-matrix domain W^s.
            while unpivoted_lu_m_matrix(obj.unpack_w(&params).as_ref(), s, false).is_none() {
                for p in &mut params {
                    *p *= 0.5;
                }
            }

            let lbfgs_cfg = LbfgsConfig {
                optim: OptimConfig {
                    max_iter: config.max_iter_per_stage,
                    grad_tol: 1e-6,
                    f_tol: 1e-10,
                    x_tol: 1e-10,
                },
                memory: 10,
                ..LbfgsConfig::default()
            };

            let res = minimize_lbfgs_b(&obj, &params, &bounds, &lbfgs_cfg)?;
            if unpivoted_lu_m_matrix(obj.unpack_w(&res.x).as_ref(), s, false).is_some() {
                params = res.x;
                last_loss = res.value;
            }
        }

        let mut w_mat = Mat::<f64>::zeros(d, d);
        for (idx, &(i, j)) in off_diag.iter().enumerate() {
            let val = params[idx] - params[m + idx];
            if val.abs() >= config.w_threshold {
                w_mat[(i, j)] = val;
            }
        }
        enforce_acyclic_dag(&mut w_mat);

        let mut dag = Cpdag::new(names);
        for i in 0..d {
            for j in 0..d {
                if w_mat[(i, j)] != 0.0 {
                    dag.set_directed(i, j);
                }
            }
        }

        let dir_bin = dag.to_directed_binary();
        let vs = varsortability(x_eff, &dir_bin)?;
        Ok(DiscoveryResult {
            algorithm: "dagma".to_owned(),
            graph: DiscoveryGraph::Dag(dag),
            weights: Some(w_mat),
            causal_order: None,
            varsortability: vs,
            standardize_inputs: config.standardize_inputs,
            n_obs: n,
            n_vars: d,
            n_ci_tests: 0,
            score: Some(last_loss),
        })
    }
}
