//! Multidimensional Scaling (**MDS**) — Classical Torgerson, Metric SMACOF, and
//! Provably Monotone Non-Metric SMACOF (`MASS::isoMDS` / `smacof` / `sklearn` parity).
//!
//! - [`MdsMethod::Classical`]: Exact $O(n^2)$ double-centered Gram eigendecomposition
//!   with $\text{GOF}_1$ and $\text{GOF}_2$ goodness-of-fit indices.
//! - [`MdsMethod::MetricSmacof`]: de Leeuw (1977) iterative majorization with $O(n^2 q)$
//!   closed-form $V^+ = \frac{1}{n}(I_n - \frac{1}{n}\mathbf{1}\mathbf{1}^\top)$ for unit
//!   weights and a single pre-factored scale-invariant SPD Cholesky solve on
//!   $A = V + \frac{\operatorname{tr}(V)}{n^2}\mathbf{1}\mathbf{1}^\top$ for arbitrary
//!   symmetric non-negative weights and missing (`NaN`) dissimilarities.
//! - [`MdsMethod::NonMetricSmacof`]: Alternating Guttman majorization + Kruskal weighted
//!   Pool-Adjacent-Violators Algorithm (PAVA) with [`MdsTieHandling::Primary`] and
//!   [`MdsTieHandling::Secondary`] + exact Moreau cone normalization
//!   $\|\hat{d}^{(t+1)}\|_W^2 = S_W$ guaranteeing non-increasing Stress-1 at every iteration.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, SoRng, validate_positive};
use so_linalg::{CholeskySolver, Mat, MatRef, SymEigSolver, mat_mul};
use so_special::NeumaierSum;

use crate::utils::{deterministic_sign_flip, serde_mat};

// =============================================================================
// Public Configuration & Result Types
// =============================================================================

/// Multidimensional scaling algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MdsMethod {
    /// Classical Torgerson metric MDS via double centering and symmetric eigendecomposition.
    #[default]
    Classical,
    /// Iterative majorization Metric SMACOF minimizing weighted raw stress / Stress-1.
    MetricSmacof,
    /// Alternating Guttman + Kruskal weighted PAVA Non-Metric SMACOF with exact Moreau
    /// cone normalization minimizing monotonic Stress-1.
    NonMetricSmacof,
}

/// Tie-breaking approach for equal dissimilarities in [`MdsMethod::NonMetricSmacof`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum MdsTieHandling {
    /// Kruskal's primary approach: ties in $\Delta$ may be untied in $\hat{d}$ (ordered by
    /// ascending configuration distance $\tilde{d}_e$ within each tied block).
    #[default]
    Primary,
    /// Kruskal's secondary approach: equal dissimilarities $\Delta_e$ are constrained to
    /// receive equal disparities $\hat{d}_e$ via block contraction before PAVA.
    Secondary,
}

/// Configuration for [`Mds`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdsConfig {
    /// Target embedding dimension $q \ge 1$ (default `2`).
    pub n_components: usize,
    /// MDS algorithm (default [`MdsMethod::Classical`]).
    pub method: MdsMethod,
    /// Tie-handling rule for `NonMetricSmacof` (default [`MdsTieHandling::Primary`]).
    pub tie_handling: MdsTieHandling,
    /// Number of initializations for SMACOF (`1` uses Classical MDS start; `> 1` adds
    /// deterministic random starts; default `1`).
    pub n_init: usize,
    /// Maximum SMACOF majorization iterations (default `300`).
    pub max_iter: usize,
    /// Absolute Stress-1 change convergence tolerance (default `1e-7`).
    pub tol: f64,
    /// Deterministic PRNG seed for extra random restarts (default `42`).
    pub seed: u64,
}

impl Default for MdsConfig {
    fn default() -> Self {
        Self {
            n_components: 2,
            method: MdsMethod::Classical,
            tie_handling: MdsTieHandling::Primary,
            n_init: 1,
            max_iter: 300,
            tol: 1e-7,
            seed: 42,
        }
    }
}

impl MdsConfig {
    /// Start a fluent [`MdsConfigBuilder`].
    #[must_use]
    pub fn builder() -> MdsConfigBuilder {
        MdsConfigBuilder {
            inner: Self::default(),
        }
    }

    /// Validate MDS hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if any parameter is out of domain.
    pub fn validate(&self) -> SoResult<()> {
        if self.n_components == 0 {
            return Err(SoError::InvalidInput(
                "mds: n_components must be >= 1".to_owned(),
            ));
        }
        if self.n_init == 0 {
            return Err(SoError::InvalidInput("mds: n_init must be >= 1".to_owned()));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "mds: max_iter must be >= 1".to_owned(),
            ));
        }
        validate_positive("mds.tol", self.tol)?;
        Ok(())
    }
}

/// Fluent builder for [`MdsConfig`].
#[derive(Debug, Clone, Default)]
pub struct MdsConfigBuilder {
    inner: MdsConfig,
}

impl MdsConfigBuilder {
    /// Set target embedding dimension $q$.
    #[must_use]
    pub fn with_n_components(mut self, n_components: usize) -> Self {
        self.inner.n_components = n_components;
        self
    }

    /// Set the MDS algorithm (`Classical`, `MetricSmacof`, or `NonMetricSmacof`).
    #[must_use]
    pub fn with_method(mut self, method: MdsMethod) -> Self {
        self.inner.method = method;
        self
    }

    /// Set tie handling for `NonMetricSmacof`.
    #[must_use]
    pub fn with_tie_handling(mut self, tie_handling: MdsTieHandling) -> Self {
        self.inner.tie_handling = tie_handling;
        self
    }

    /// Set the number of SMACOF starts (`>= 1`).
    #[must_use]
    pub fn with_n_init(mut self, n_init: usize) -> Self {
        self.inner.n_init = n_init;
        self
    }

    /// Set maximum SMACOF iterations.
    #[must_use]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.inner.max_iter = max_iter;
        self
    }

    /// Set Stress-1 convergence tolerance.
    #[must_use]
    pub fn with_tol(mut self, tol: f64) -> Self {
        self.inner.tol = tol;
        self
    }

    /// Set PRNG seed for additional SMACOF starts.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.inner.seed = seed;
        self
    }
}

impl ConfigBuilder for MdsConfigBuilder {
    type Config = MdsConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.inner.validate()?;
        Ok(self.inner)
    }
}

/// Fitted Multidimensional Scaling result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MdsFit {
    /// Algorithm used to produce this embedding.
    pub method: MdsMethod,
    /// Number of embedded objects $n$.
    pub n_samples: usize,
    /// Target embedding dimension $q$.
    pub n_components: usize,
    /// Column-centered embedding coordinates $X \in \mathbb{R}^{n \times q}$.
    #[serde(with = "serde_mat")]
    pub coords: Mat<f64>,
    /// All $n$ eigenvalues of the double-centered Gram matrix in descending order
    /// (populated for [`MdsMethod::Classical`]).
    pub eigenvalues: Option<Vec<f64>>,
    /// Classical MDS $\text{GOF}_1 = \frac{\sum_{k=1}^q \max(\lambda_k, 0)}{\sum_{k=1}^n |\lambda_k|}$.
    pub gof_1: Option<f64>,
    /// Classical MDS $\text{GOF}_2 = \frac{\sum_{k=1}^q \max(\lambda_k, 0)}{\sum_{k=1}^n \max(\lambda_k, 0)}$.
    pub gof_2: Option<f64>,
    /// Weighted raw stress $\sigma_r = \sum_{i < j} w_{ij} (\hat{d}_{ij} - d_{ij}(X))^2$.
    pub raw_stress: f64,
    /// Kruskal Stress-1 $\sqrt{\sigma_r / \sum_{i < j} w_{ij} \hat{d}_{ij}^2}$.
    pub stress_1: f64,
    /// Symmetric $n \times n$ disparities $\hat{d}_{ij}$ (populated for SMACOF methods).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disparities: Option<Vec<f64>>,
    /// Per-iteration Stress-1 history across the winning SMACOF run (empty for `Classical`).
    pub stress_history: Vec<f64>,
    /// Whether the algorithm converged within `max_iter`.
    pub converged: bool,
    /// Number of majorization iterations executed (`1` for `Classical`).
    pub iterations: usize,
}

impl MdsFit {
    /// Reconstruct the symmetric $n \times n$ disparity matrix $\hat{d}$ when present.
    #[must_use]
    pub fn disparities_mat(&self) -> Option<Mat<f64>> {
        let flat = self.disparities.as_ref()?;
        let n = self.n_samples;
        if flat.len() != n * n {
            return None;
        }
        Some(Mat::from_fn(n, n, |i, j| flat[i * n + j]))
    }
}

/// Entry-point estimator for Classical, Metric SMACOF, and Non-Metric SMACOF MDS.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mds;

impl Mds {
    /// Start a fluent [`MdsConfigBuilder`].
    #[must_use]
    pub fn builder() -> MdsConfigBuilder {
        MdsConfig::builder()
    }

    /// Fit an unweighted MDS embedding on symmetric dissimilarity matrix `dissimilarities` ($n \times n$).
    ///
    /// For `MetricSmacof` and `NonMetricSmacof`, symmetric off-diagonal `NaN` entries are
    /// treated as missing observations ($w_{ij} = 0$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, asymmetry, negative entries, disconnected
    /// missingness graph, or invalid `cfg`.
    pub fn fit(dissimilarities: MatRef<'_, f64>, cfg: &MdsConfig) -> SoResult<MdsFit> {
        Self::fit_weighted(dissimilarities, None, cfg)
    }

    /// Fit a weighted MDS embedding with optional symmetric non-negative weight matrix
    /// `weights` ($n \times n$, zero diagonal).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid matrices, disconnected weight graph, or invalid `cfg`.
    pub fn fit_weighted(
        dissimilarities: MatRef<'_, f64>,
        weights: Option<MatRef<'_, f64>>,
        cfg: &MdsConfig,
    ) -> SoResult<MdsFit> {
        cfg.validate()?;
        let n = dissimilarities.nrows();
        if n < 2 || dissimilarities.ncols() != n {
            return Err(SoError::InvalidInput(format!(
                "mds: dissimilarities must be square with n >= 2, got ({n}, {})",
                dissimilarities.ncols()
            )));
        }
        if cfg.n_components > n {
            return Err(SoError::InvalidInput(format!(
                "mds: n_components ({}) cannot exceed n ({n})",
                cfg.n_components
            )));
        }

        let allow_nan = cfg.method != MdsMethod::Classical;
        let (delta, w_mat, unit_weights) =
            validate_dissim_and_weights(dissimilarities, weights, allow_nan)?;

        match cfg.method {
            MdsMethod::Classical => fit_classical(&delta, cfg.n_components),
            MdsMethod::MetricSmacof => fit_metric_smacof(&delta, &w_mat, unit_weights, cfg),
            MdsMethod::NonMetricSmacof => fit_nonmetric_smacof(&delta, &w_mat, unit_weights, cfg),
        }
    }
}

// =============================================================================
// Validation & Graph Connectivity
// =============================================================================

fn validate_dissim_and_weights(
    dissim: MatRef<'_, f64>,
    weights: Option<MatRef<'_, f64>>,
    allow_nan: bool,
) -> SoResult<(Mat<f64>, Mat<f64>, bool)> {
    let n = dissim.nrows();
    if let Some(w) = weights
        && (w.nrows() != n || w.ncols() != n)
    {
        return Err(SoError::DimensionMismatch {
            context: "mds weights matrix dimensions".to_owned(),
            expected: n,
            actual: if w.nrows() != n { w.nrows() } else { w.ncols() },
        });
    }

    let mut delta = Mat::<f64>::zeros(n, n);
    let mut w_mat = Mat::<f64>::zeros(n, n);
    let mut unit_weights = true;

    for i in 0..n {
        let d_ii = dissim[(i, i)];
        if !d_ii.is_finite() || d_ii.abs() > 1e-10 {
            return Err(SoError::InvalidInput(format!(
                "mds: diagonal dissimilarity ({i}, {i}) must be 0, got {d_ii}"
            )));
        }
        if let Some(w) = weights {
            let w_ii = w[(i, i)];
            if !w_ii.is_finite() || w_ii < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "mds: invalid diagonal weight at ({i}, {i}): {w_ii}"
                )));
            }
        }
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let a = dissim[(i, j)];
            let b = dissim[(j, i)];

            let is_missing = if a.is_nan() || b.is_nan() {
                if !allow_nan {
                    return Err(SoError::NonFiniteInput {
                        name: "dissimilarities".to_owned(),
                        index: j * n + i,
                    });
                }
                if !(a.is_nan() && b.is_nan()) {
                    return Err(SoError::InvalidInput(format!(
                        "mds: asymmetric NaN dissimilarity at ({i}, {j})"
                    )));
                }
                true
            } else {
                if !a.is_finite() || !b.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "dissimilarities".to_owned(),
                        index: j * n + i,
                    });
                }
                if a < 0.0 || b < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "mds: negative dissimilarity at ({i}, {j}): ({a}, {b})"
                    )));
                }
                let tol = 1e-8 * a.abs().max(b.abs()).max(1.0);
                if (a - b).abs() > tol {
                    return Err(SoError::InvalidInput(format!(
                        "mds: dissimilarity matrix is not symmetric at ({i}, {j}): {a} != {b}"
                    )));
                }
                false
            };

            let w_ij = if let Some(w) = weights {
                let wa = w[(i, j)];
                let wb = w[(j, i)];
                if !wa.is_finite() || !wb.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: "weights".to_owned(),
                        index: j * n + i,
                    });
                }
                if wa < 0.0 || wb < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "mds: negative weight at ({i}, {j})"
                    )));
                }
                let tol = 1e-8 * wa.abs().max(wb.abs()).max(1.0);
                if (wa - wb).abs() > tol {
                    return Err(SoError::InvalidInput(format!(
                        "mds: weight matrix is not symmetric at ({i}, {j}): {wa} != {wb}"
                    )));
                }
                if is_missing { 0.0 } else { wa.midpoint(wb) }
            } else if is_missing {
                0.0
            } else {
                1.0
            };

            if w_ij != 1.0 {
                unit_weights = false;
            }
            let d_val = if is_missing { 0.0 } else { a.midpoint(b) };
            delta[(i, j)] = d_val;
            delta[(j, i)] = d_val;
            w_mat[(i, j)] = w_ij;
            w_mat[(j, i)] = w_ij;
        }
    }

    if !unit_weights && !is_weight_graph_connected(w_mat.as_ref()) {
        return Err(SoError::InvalidInput(
            "mds: active weight/non-missing dissimilarity graph is disconnected".to_owned(),
        ));
    }

    Ok((delta, w_mat, unit_weights))
}

fn is_weight_graph_connected(w: MatRef<'_, f64>) -> bool {
    let n = w.nrows();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::with_capacity(n);
    visited[0] = true;
    queue.push_back(0);
    let mut count = 1usize;
    while let Some(u) = queue.pop_front() {
        for v in 0..n {
            if !visited[v] && w[(u, v)] > 0.0 {
                visited[v] = true;
                count += 1;
                queue.push_back(v);
            }
        }
    }
    count == n
}

// =============================================================================
// 1. Classical Torgerson MDS
// =============================================================================

fn classical_coords_and_spectrum(
    delta: MatRef<'_, f64>,
    q: usize,
) -> SoResult<(Mat<f64>, Vec<f64>, f64, f64)> {
    let n = delta.nrows();
    let nf = n as f64;
    let mut d2 = Mat::<f64>::zeros(n, n);
    let mut row_means = vec![0.0_f64; n];
    let mut grand = NeumaierSum::new();

    for i in 0..n {
        let mut rs = NeumaierSum::new();
        for j in 0..n {
            let v = delta[(i, j)] * delta[(i, j)];
            d2[(i, j)] = v;
            rs.add(v);
        }
        let rm = rs.sum() / nf;
        row_means[i] = rm;
        grand.add(rm);
    }
    let grand_mean = grand.sum() / nf;

    let mut g = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let val = -0.5 * (d2[(i, j)] - row_means[i] - row_means[j] + grand_mean);
            g[(i, j)] = val;
            g[(j, i)] = val;
        }
    }

    let eig = SymEigSolver::factor(g.as_ref())?;
    let evals_asc = eig.eigenvalues();
    let evecs_asc = eig.eigenvectors();

    let mut evals_desc = Vec::with_capacity(n);
    let mut abs_sum = NeumaierSum::new();
    let mut pos_sum = NeumaierSum::new();
    for idx in (0..n).rev() {
        let lam = evals_asc[idx];
        evals_desc.push(lam);
        abs_sum.add(lam.abs());
        if lam > 0.0 {
            pos_sum.add(lam);
        }
    }

    let mut q_mat = Mat::<f64>::zeros(n, q);
    let mut top_pos = NeumaierSum::new();
    for k in 0..q {
        let src = n - 1 - k;
        let lam = evals_asc[src];
        if lam > 0.0 {
            top_pos.add(lam);
        }
        for i in 0..n {
            q_mat[(i, k)] = evecs_asc[(i, src)];
        }
    }
    deterministic_sign_flip(&mut q_mat, None);

    let mut coords = Mat::<f64>::zeros(n, q);
    for k in 0..q {
        let scale = evals_desc[k].max(0.0).sqrt();
        for i in 0..n {
            coords[(i, k)] = scale * q_mat[(i, k)];
        }
    }
    center_columns_in_place(&mut coords);

    let tp = top_pos.sum();
    let gof_1 = if abs_sum.sum() > 0.0 {
        (tp / abs_sum.sum()).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let gof_2 = if pos_sum.sum() > 0.0 {
        (tp / pos_sum.sum()).clamp(0.0, 1.0)
    } else {
        1.0
    };

    Ok((coords, evals_desc, gof_1, gof_2))
}

fn fit_classical(delta: &Mat<f64>, q: usize) -> SoResult<MdsFit> {
    let n = delta.nrows();
    let (coords, evals_desc, gof_1, gof_2) = classical_coords_and_spectrum(delta.as_ref(), q)?;

    let mut raw_acc = NeumaierSum::new();
    let mut denom_acc = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let d_hat = delta[(i, j)];
            let d_ij = row_euclidean_dist(coords.as_ref(), i, j);
            let diff = d_hat - d_ij;
            raw_acc.add(diff * diff);
            denom_acc.add(d_hat * d_hat);
        }
    }
    let raw_stress = raw_acc.sum().max(0.0);
    let denom = denom_acc.sum();
    let stress_1 = if denom > 0.0 {
        (raw_stress / denom).sqrt()
    } else {
        0.0
    };

    Ok(MdsFit {
        method: MdsMethod::Classical,
        n_samples: n,
        n_components: q,
        coords,
        eigenvalues: Some(evals_desc),
        gof_1: Some(gof_1),
        gof_2: Some(gof_2),
        raw_stress,
        stress_1,
        disparities: None,
        stress_history: Vec::new(),
        converged: true,
        iterations: 1,
    })
}

// =============================================================================
// SMACOF Helpers: Scale-Invariant Laplacian V^+, Guttman Step, Centering
// =============================================================================

enum VPlusSolver {
    UnitWeights { inv_n: f64 },
    WeightedCholesky(CholeskySolver),
}

impl VPlusSolver {
    fn build(w: MatRef<'_, f64>, unit_weights: bool) -> SoResult<Self> {
        let n = w.nrows();
        if unit_weights {
            return Ok(Self::UnitWeights {
                inv_n: 1.0 / (n as f64),
            });
        }

        // Build Laplacian V and apply scale-invariant shift A = V + (tr(V) / n^2) 1 1^T.
        let mut v_mat = Mat::<f64>::zeros(n, n);
        let mut tr_v = NeumaierSum::new();
        for i in 0..n {
            let mut deg = NeumaierSum::new();
            for j in 0..n {
                if i != j {
                    let wij = w[(i, j)];
                    v_mat[(i, j)] = -wij;
                    deg.add(wij);
                }
            }
            let d_ii = deg.sum();
            v_mat[(i, i)] = d_ii;
            tr_v.add(d_ii);
        }

        let shift = tr_v.sum() / ((n * n) as f64);
        let mut a_mat = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a_mat[(i, j)] = v_mat[(i, j)] + shift;
            }
        }
        let chol = CholeskySolver::factor(a_mat.as_ref())?;
        Ok(Self::WeightedCholesky(chol))
    }

    /// Compute $X_{\text{next}} = V^+ (B(X; \hat{d}) X)$ and column-center.
    fn apply_guttman(&self, bx: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        let mut out = match self {
            Self::UnitWeights { inv_n } => {
                Mat::from_fn(bx.nrows(), bx.ncols(), |i, k| bx[(i, k)] * (*inv_n))
            }
            Self::WeightedCholesky(chol) => chol.solve_mat(bx)?,
        };
        center_columns_in_place(&mut out);
        Ok(out)
    }
}

#[inline]
fn row_euclidean_dist(x: MatRef<'_, f64>, i: usize, j: usize) -> f64 {
    let q = x.ncols();
    let mut s = 0.0_f64;
    for k in 0..q {
        let d = x[(i, k)] - x[(j, k)];
        s += d * d;
    }
    s.sqrt()
}

fn center_columns_in_place(x: &mut Mat<f64>) {
    let n = x.nrows();
    let q = x.ncols();
    if n == 0 {
        return;
    }
    let inv_n = 1.0 / (n as f64);
    for k in 0..q {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            s.add(x[(i, k)]);
        }
        let mean = s.sum() * inv_n;
        for i in 0..n {
            x[(i, k)] -= mean;
        }
    }
}

fn guttman_transform(
    x: MatRef<'_, f64>,
    d_hat: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    v_plus: &VPlusSolver,
) -> SoResult<Mat<f64>> {
    let n = x.nrows();
    let mut b_mat = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = w[(i, j)];
            if wij <= 0.0 {
                continue;
            }
            let dist = row_euclidean_dist(x, i, j);
            if dist > 1e-12 {
                let bij = -wij * (d_hat[(i, j)] / dist);
                b_mat[(i, j)] = bij;
                b_mat[(j, i)] = bij;
                b_mat[(i, i)] -= bij;
                b_mat[(j, j)] -= bij;
            }
        }
    }
    let bx = mat_mul(b_mat.as_ref(), x)?;
    v_plus.apply_guttman(bx.as_ref())
}

fn build_classical_init(
    delta: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    q: usize,
) -> SoResult<Mat<f64>> {
    let n = delta.nrows();
    let mut sum_obs = NeumaierSum::new();
    let mut cnt_obs = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            if w[(i, j)] > 0.0 {
                sum_obs.add(delta[(i, j)]);
                cnt_obs += 1;
            }
        }
    }
    let mean_d = if cnt_obs > 0 {
        sum_obs.sum() / (cnt_obs as f64)
    } else {
        1.0
    };
    let mut filled = delta.to_owned_mat();
    for i in 0..n {
        for j in (i + 1)..n {
            if w[(i, j)] <= 0.0 {
                filled[(i, j)] = mean_d;
                filled[(j, i)] = mean_d;
            }
        }
    }
    let (coords, _, _, _) = classical_coords_and_spectrum(filled.as_ref(), q)?;
    Ok(coords)
}

fn random_centered_init(n: usize, q: usize, scale: f64, rng: &mut SoRng) -> Mat<f64> {
    let mut x = Mat::from_fn(n, q, |_, _| scale * rng.standard_normal());
    center_columns_in_place(&mut x);
    x
}

// =============================================================================
// 2. Metric SMACOF
// =============================================================================

fn fit_metric_smacof(
    delta: &Mat<f64>,
    w_mat: &Mat<f64>,
    unit_weights: bool,
    cfg: &MdsConfig,
) -> SoResult<MdsFit> {
    let n = delta.nrows();
    let q = cfg.n_components;
    let v_plus = VPlusSolver::build(w_mat.as_ref(), unit_weights)?;

    let mut denom_acc = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = w_mat[(i, j)];
            if wij > 0.0 {
                let dij = delta[(i, j)];
                denom_acc.add(wij * dij * dij);
            }
        }
    }
    let denom = denom_acc.sum();
    let avg_scale = (denom / ((n * (n - 1)) as f64).max(1.0)).sqrt().max(1.0);

    let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
    let mut best_fit: Option<MdsFit> = None;

    for (init_idx, mut rng) in streams.into_iter().enumerate() {
        let mut x = if init_idx == 0 {
            let c0 = build_classical_init(delta.as_ref(), w_mat.as_ref(), q)?;
            if weighted_dist_sq_norm(c0.as_ref(), w_mat.as_ref()) > 0.0 {
                c0
            } else {
                random_centered_init(n, q, avg_scale, &mut rng)
            }
        } else {
            random_centered_init(n, q, avg_scale, &mut rng)
        };

        let mut prev_stress = metric_stress_1(x.as_ref(), delta.as_ref(), w_mat.as_ref(), denom).1;
        let mut history = Vec::with_capacity(cfg.max_iter + 1);
        history.push(prev_stress);
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 1..=cfg.max_iter {
            iters = iter;
            x = guttman_transform(x.as_ref(), delta.as_ref(), w_mat.as_ref(), &v_plus)?;
            let (_, s1) = metric_stress_1(x.as_ref(), delta.as_ref(), w_mat.as_ref(), denom);
            history.push(s1);
            if (prev_stress - s1).abs() <= cfg.tol || s1 <= 1e-12 {
                converged = true;
                break;
            }
            prev_stress = s1;
        }

        let (raw_stress, stress_1) =
            metric_stress_1(x.as_ref(), delta.as_ref(), w_mat.as_ref(), denom);
        let mut disp_flat = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                disp_flat[i * n + j] = delta[(i, j)];
            }
        }

        let cand = MdsFit {
            method: MdsMethod::MetricSmacof,
            n_samples: n,
            n_components: q,
            coords: x,
            eigenvalues: None,
            gof_1: None,
            gof_2: None,
            raw_stress,
            stress_1,
            disparities: Some(disp_flat),
            stress_history: history,
            converged,
            iterations: iters,
        };

        if best_fit.as_ref().is_none_or(|b| cand.stress_1 < b.stress_1) {
            best_fit = Some(cand);
        }
    }

    best_fit
        .ok_or_else(|| SoError::NumericalInstability("mds: no SMACOF runs completed".to_owned()))
}

fn metric_stress_1(
    x: MatRef<'_, f64>,
    d_hat: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    denom: f64,
) -> (f64, f64) {
    let n = x.nrows();
    let mut raw = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = w[(i, j)];
            if wij <= 0.0 {
                continue;
            }
            let diff = d_hat[(i, j)] - row_euclidean_dist(x, i, j);
            raw.add(wij * diff * diff);
        }
    }
    let raw_val = raw.sum().max(0.0);
    let s1 = if denom > 0.0 {
        (raw_val / denom).sqrt()
    } else {
        0.0
    };
    (raw_val, s1)
}

fn weighted_dist_sq_norm(x: MatRef<'_, f64>, w: MatRef<'_, f64>) -> f64 {
    let n = x.nrows();
    let mut acc = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = w[(i, j)];
            if wij > 0.0 {
                let d = row_euclidean_dist(x, i, j);
                acc.add(wij * d * d);
            }
        }
    }
    acc.sum()
}

// =============================================================================
// 3. Non-Metric SMACOF (Exact Moreau Cone Monotone Stress-1 + Weighted PAVA)
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct ActivePair {
    i: usize,
    j: usize,
    delta: f64,
    weight: f64,
}

/// Weighted Pool Adjacent Violators Algorithm (PAVA) enforcing non-decreasing output.
fn weighted_pava(values: &[f64], weights: &[f64]) -> Vec<f64> {
    let m = values.len();
    let mut stack_val: Vec<f64> = Vec::with_capacity(m);
    let mut stack_w: Vec<f64> = Vec::with_capacity(m);
    let mut stack_cnt: Vec<usize> = Vec::with_capacity(m);

    for (&v, &w) in values.iter().zip(weights.iter()) {
        stack_val.push(v);
        stack_w.push(w);
        stack_cnt.push(1);

        while stack_val.len() >= 2 {
            let len = stack_val.len();
            if stack_val[len - 2] > stack_val[len - 1] {
                let w1 = stack_w[len - 2];
                let w2 = stack_w[len - 1];
                let w_tot = w1 + w2;
                let merged_val = (stack_val[len - 2] * w1 + stack_val[len - 1] * w2) / w_tot;
                let merged_cnt = stack_cnt[len - 2] + stack_cnt[len - 1];
                stack_val.pop();
                stack_w.pop();
                stack_cnt.pop();
                stack_val[len - 2] = merged_val;
                stack_w[len - 2] = w_tot;
                stack_cnt[len - 2] = merged_cnt;
            } else {
                break;
            }
        }
    }

    let mut out = Vec::with_capacity(m);
    for (&v, &cnt) in stack_val.iter().zip(stack_cnt.iter()) {
        for _ in 0..cnt {
            out.push(v);
        }
    }
    out
}

/// Apply Kruskal weighted PAVA + Moreau cone normalization $\|\hat{d}\|_W^2 = S_W$.
fn kruskal_disparities(
    pairs: &[ActivePair],
    tie_blocks: &[(usize, usize)],
    d_tilde: &[f64],
    tie_handling: MdsTieHandling,
    s_w: f64,
    out_d_hat: &mut [f64],
) {
    let m = pairs.len();
    match tie_handling {
        MdsTieHandling::Primary => {
            let mut order: Vec<usize> = (0..m).collect();
            for &(start, end) in tie_blocks {
                if end - start > 1 {
                    order[start..end].sort_by(|&a, &b| {
                        d_tilde[a].total_cmp(&d_tilde[b]).then_with(|| a.cmp(&b))
                    });
                }
            }
            let vals: Vec<f64> = order.iter().map(|&idx| d_tilde[idx]).collect();
            let wts: Vec<f64> = order.iter().map(|&idx| pairs[idx].weight).collect();
            let iso = weighted_pava(&vals, &wts);
            for (&orig_idx, &v) in order.iter().zip(iso.iter()) {
                out_d_hat[orig_idx] = v.max(0.0);
            }
        }
        MdsTieHandling::Secondary => {
            let g = tie_blocks.len();
            let mut blk_vals = Vec::with_capacity(g);
            let mut blk_wts = Vec::with_capacity(g);
            for &(start, end) in tie_blocks {
                let mut w_sum = 0.0_f64;
                let mut wd_sum = 0.0_f64;
                for idx in start..end {
                    let w = pairs[idx].weight;
                    w_sum += w;
                    wd_sum += w * d_tilde[idx];
                }
                blk_wts.push(w_sum);
                blk_vals.push(wd_sum / w_sum);
            }
            let iso_blk = weighted_pava(&blk_vals, &blk_wts);
            for (&(start, end), &v) in tie_blocks.iter().zip(iso_blk.iter()) {
                let v_nonneg = v.max(0.0);
                for slot in &mut out_d_hat[start..end] {
                    *slot = v_nonneg;
                }
            }
        }
    }

    // Moreau cone normalization: ||d_hat||_W^2 = S_W.
    let mut norm_sq = NeumaierSum::new();
    for (idx, p) in pairs.iter().enumerate() {
        let v = out_d_hat[idx];
        norm_sq.add(p.weight * v * v);
    }
    let ns = norm_sq.sum();
    if ns > 0.0 {
        let scale = (s_w / ns).sqrt();
        for slot in out_d_hat.iter_mut() {
            *slot *= scale;
        }
    } else {
        for slot in out_d_hat.iter_mut() {
            *slot = 1.0;
        }
    }
}

fn fit_nonmetric_smacof(
    delta: &Mat<f64>,
    w_mat: &Mat<f64>,
    unit_weights: bool,
    cfg: &MdsConfig,
) -> SoResult<MdsFit> {
    let n = delta.nrows();
    let q = cfg.n_components;
    let v_plus = VPlusSolver::build(w_mat.as_ref(), unit_weights)?;

    // Collect active pairs (i < j, w_ij > 0) sorted ascending by delta.
    let mut pairs = Vec::new();
    let mut s_w_acc = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let wij = w_mat[(i, j)];
            if wij > 0.0 {
                pairs.push(ActivePair {
                    i,
                    j,
                    delta: delta[(i, j)],
                    weight: wij,
                });
                s_w_acc.add(wij);
            }
        }
    }
    let s_w = s_w_acc.sum();
    if pairs.is_empty() || s_w <= 0.0 {
        return Err(SoError::InvalidInput(
            "mds: no positive-weight dissimilarity pairs".to_owned(),
        ));
    }

    pairs.sort_by(|a, b| {
        a.delta
            .total_cmp(&b.delta)
            .then_with(|| a.i.cmp(&b.i))
            .then_with(|| a.j.cmp(&b.j))
    });

    // Identify contiguous tied-delta blocks.
    let mut tie_blocks = Vec::new();
    let mut blk_start = 0usize;
    while blk_start < pairs.len() {
        let mut blk_end = blk_start + 1;
        while blk_end < pairs.len() && pairs[blk_end].delta == pairs[blk_start].delta {
            blk_end += 1;
        }
        tie_blocks.push((blk_start, blk_end));
        blk_start = blk_end;
    }

    let m = pairs.len();
    let streams = SoRng::seed(cfg.seed).split_streams(cfg.n_init);
    let mut best_fit: Option<MdsFit> = None;

    for (init_idx, mut rng) in streams.into_iter().enumerate() {
        let mut x = if init_idx == 0 {
            let c0 = build_classical_init(delta.as_ref(), w_mat.as_ref(), q)?;
            if weighted_dist_sq_norm(c0.as_ref(), w_mat.as_ref()) > 0.0 {
                c0
            } else {
                random_centered_init(n, q, 1.0, &mut rng)
            }
        } else {
            random_centered_init(n, q, 1.0, &mut rng)
        };

        // Scale X^(0) once so ||d(X^(0))||_W^2 = S_W.
        let init_norm_sq = weighted_dist_sq_norm(x.as_ref(), w_mat.as_ref());
        if init_norm_sq > 0.0 {
            let s = (s_w / init_norm_sq).sqrt();
            for i in 0..n {
                for k in 0..q {
                    x[(i, k)] *= s;
                }
            }
        }

        let mut d_tilde = vec![0.0_f64; m];
        let mut d_hat_vec = vec![0.0_f64; m];
        let mut d_hat_mat = Mat::<f64>::zeros(n, n);

        // Initial disparities d_hat^(0) via Kruskal weighted PAVA + Moreau normalization.
        for (idx, p) in pairs.iter().enumerate() {
            d_tilde[idx] = row_euclidean_dist(x.as_ref(), p.i, p.j);
        }
        kruskal_disparities(
            &pairs,
            &tie_blocks,
            &d_tilde,
            cfg.tie_handling,
            s_w,
            &mut d_hat_vec,
        );
        for (idx, p) in pairs.iter().enumerate() {
            let v = d_hat_vec[idx];
            d_hat_mat[(p.i, p.j)] = v;
            d_hat_mat[(p.j, p.i)] = v;
        }

        let mut prev_stress = nonmetric_stress(&pairs, &d_tilde, &d_hat_vec, s_w).1;
        let mut history = Vec::with_capacity(cfg.max_iter + 1);
        history.push(prev_stress);
        let mut converged = false;
        let mut iters = 0usize;

        for iter in 1..=cfg.max_iter {
            iters = iter;
            // 1. Guttman step (do NOT rescale X^(t+1)!).
            x = guttman_transform(x.as_ref(), d_hat_mat.as_ref(), w_mat.as_ref(), &v_plus)?;

            // 2. Pairwise distances d_tilde = d(X^(t+1)).
            for (idx, p) in pairs.iter().enumerate() {
                d_tilde[idx] = row_euclidean_dist(x.as_ref(), p.i, p.j);
            }

            // 3. Kruskal weighted PAVA + Moreau cone normalization on disparities ONLY.
            kruskal_disparities(
                &pairs,
                &tie_blocks,
                &d_tilde,
                cfg.tie_handling,
                s_w,
                &mut d_hat_vec,
            );
            for (idx, p) in pairs.iter().enumerate() {
                let v = d_hat_vec[idx];
                d_hat_mat[(p.i, p.j)] = v;
                d_hat_mat[(p.j, p.i)] = v;
            }

            let (_, s1) = nonmetric_stress(&pairs, &d_tilde, &d_hat_vec, s_w);
            history.push(s1);
            if (prev_stress - s1).abs() <= cfg.tol || s1 <= 1e-12 {
                converged = true;
                break;
            }
            prev_stress = s1;
        }

        let (raw_stress, stress_1) = nonmetric_stress(&pairs, &d_tilde, &d_hat_vec, s_w);
        let mut disp_flat = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                disp_flat[i * n + j] = d_hat_mat[(i, j)];
            }
        }

        let cand = MdsFit {
            method: MdsMethod::NonMetricSmacof,
            n_samples: n,
            n_components: q,
            coords: x,
            eigenvalues: None,
            gof_1: None,
            gof_2: None,
            raw_stress,
            stress_1,
            disparities: Some(disp_flat),
            stress_history: history,
            converged,
            iterations: iters,
        };

        if best_fit.as_ref().is_none_or(|b| cand.stress_1 < b.stress_1) {
            best_fit = Some(cand);
        }
    }

    best_fit.ok_or_else(|| {
        SoError::NumericalInstability("mds: no non-metric SMACOF runs completed".to_owned())
    })
}

fn nonmetric_stress(pairs: &[ActivePair], d_tilde: &[f64], d_hat: &[f64], s_w: f64) -> (f64, f64) {
    let mut raw = NeumaierSum::new();
    for (idx, p) in pairs.iter().enumerate() {
        let diff = d_hat[idx] - d_tilde[idx];
        raw.add(p.weight * diff * diff);
    }
    let raw_val = raw.sum().max(0.0);
    let s1 = (raw_val / s_w).sqrt();
    (raw_val, s1)
}
