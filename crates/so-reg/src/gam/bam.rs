//! Big Additive Models (`BamModel`, `BamConfig`, `BamFit`):
//! - `discrete = false`: out-of-core chunked triangular QR via
//!   [`so_linalg::update_triangular_qr_panel_in_place`] & deterministic tree-reduction
//!   [`so_linalg::merge_triangular_qr_into`] (`<= 1e-12` equivalence with dense [`crate::gam::GamModel`]).
//! - `discrete = true`: Wood et al. (2017) covariate discretization into $B_{\max}$ bins with
//!   $O(N S)$ gather and $O(B^2 p)$ BLAS-3 binned cross-products avoiding full $N \times p$ materialization.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    CoefficientRow, ConfigBuilder, FitDiagnostics, PostEstimable, Predictable, SoError, SoResult,
    SummaryTable, TabularFit, VcovKind, WeightKind, validate_finite_slice, validate_non_empty,
    validate_positive,
};
use so_infer::{EstimateVec, HypothesisTarget, PredictScale, Rows, Sample, SingleIndexPredictor};
use so_linalg::{
    Mat, MatRef, Par, SymEigSolver, Workspace, cholesky_with_jitter, get_global_parallelism,
    map_error, mat_mul, mat_vec_mul, mat_vec_update, merge_triangular_qr_into,
    triangular_qr_merge_workspace_bytes, triangular_qr_panel_workspace_bytes,
    update_triangular_qr_panel_in_place, validate_finite_mat,
};

use crate::gam::basis::{
    FittedSmoothBlock, SmoothTerm, fit_smooth_block, fit_smooth_block_weighted,
};
use crate::gam::reml::{
    GamSmoothingMethod, GaussianSufficientStats, PenaltyBlock, SmoothTestRow, assemble_u_plus,
    compute_post_fit_stats, eval_gaussian_criterion, optimize_gaussian_smoothing,
    r_factor_from_gram,
};
use crate::gam::{GamFit, GamSpec, GamTermPrediction, gather_columns};
use crate::glm::{GlmFamily, GlmLink};
use crate::utils::{serde_mat, std_errors_from_vcov, symmetrize};

/// Configuration for [`BamModel::fit_spec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BamConfig {
    /// Core GAM specification (smoothing method, link, tolerances, intercept, alpha).
    pub spec: GamSpec,
    /// Row chunk size $C$ for out-of-core streaming triangular QR when `discrete = false` (default `10_000`).
    pub chunk_size: usize,
    /// Enable Wood et al. (2017) covariate binning (`true`) vs exact streaming chunked QR (`false`).
    pub discrete: bool,
    /// Maximum bins $B_{\max}$ for 1D smooth discretization (default `1000`).
    pub n_discrete_bins: usize,
    /// Maximum marginal bins for 2D tensor smooth discretization (default `100`; capped at `25` for $D \ge 3$).
    pub tensor_marginal_bins: usize,
}

impl Default for BamConfig {
    fn default() -> Self {
        Self {
            spec: GamSpec::default(),
            chunk_size: 10_000,
            discrete: false,
            n_discrete_bins: 1000,
            tensor_marginal_bins: 100,
        }
    }
}

impl BamConfig {
    /// Create a fluent [`BamConfigBuilder`] starting from defaults.
    #[must_use]
    pub fn builder() -> BamConfigBuilder {
        BamConfigBuilder::default()
    }

    /// Validate all fields of this [`BamConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if chunk size, bin counts, or GAM spec are invalid.
    pub fn validate(&self) -> SoResult<()> {
        self.spec.validate()?;
        if self.chunk_size == 0 {
            return Err(SoError::InvalidInput(
                "BamConfig::chunk_size must be at least 1".to_owned(),
            ));
        }
        if self.n_discrete_bins < 4 {
            return Err(SoError::InvalidInput(format!(
                "BamConfig::n_discrete_bins must be >= 4, got {}",
                self.n_discrete_bins
            )));
        }
        if self.tensor_marginal_bins < 2 {
            return Err(SoError::InvalidInput(format!(
                "BamConfig::tensor_marginal_bins must be >= 2, got {}",
                self.tensor_marginal_bins
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`BamConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BamConfigBuilder {
    config: BamConfig,
}

impl BamConfigBuilder {
    /// Select smoothing criterion (`Reml`, `Ml`, `Gcv`, `Ubre`, or `Fixed`).
    #[must_use]
    pub const fn with_method(mut self, method: GamSmoothingMethod) -> Self {
        self.config.spec.method = method;
        self
    }

    /// Override the link function.
    #[must_use]
    pub const fn with_link(mut self, link: GlmLink) -> Self {
        self.config.spec.link = Some(link);
        self
    }

    /// Supply fixed smoothing parameters $\lambda_j \ge 0$.
    #[must_use]
    pub fn with_lambdas(mut self, lambdas: Vec<f64>) -> Self {
        self.config.spec.lambdas = Some(lambdas);
        self
    }

    /// Control automatic global intercept inclusion.
    #[must_use]
    pub const fn with_include_intercept(mut self, include: bool) -> Self {
        self.config.spec.include_intercept = include;
        self
    }

    /// Set maximum PIRLS / fREML iterations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.config.spec.max_iter = max_iter;
        self
    }

    /// Set convergence tolerance.
    #[must_use]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.config.spec.tol = tol;
        self
    }

    /// Set confidence-interval significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.spec.alpha = alpha;
        self
    }

    /// Set parametric column names.
    #[must_use]
    pub fn with_param_names(mut self, names: Vec<String>) -> Self {
        self.config.spec.param_names = Some(names);
        self
    }

    /// Set chunk size for streaming triangular QR.
    #[must_use]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.config.chunk_size = chunk_size;
        self
    }

    /// Enable or disable Wood et al. (2017) covariate discretization.
    #[must_use]
    pub const fn with_discrete(mut self, discrete: bool) -> Self {
        self.config.discrete = discrete;
        self
    }

    /// Set maximum 1D discretization bins (default `1000`).
    #[must_use]
    pub const fn with_n_discrete_bins(mut self, bins: usize) -> Self {
        self.config.n_discrete_bins = bins;
        self
    }

    /// Set maximum marginal bins for tensor smooth discretization (default `100`).
    #[must_use]
    pub const fn with_tensor_marginal_bins(mut self, bins: usize) -> Self {
        self.config.tensor_marginal_bins = bins;
        self
    }
}

impl ConfigBuilder for BamConfigBuilder {
    type Config = BamConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Fitted Big Additive Model (`BamModel::fit_spec`) supporting full [`Predictable`],
/// [`PostEstimable`], [`SingleIndexPredictor`], `predict_terms`, `to_estimate_vec`, and `summary`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BamFit {
    /// Underlying GAM fit results (coefficients, covariances, smooth blocks, tests, fitted values).
    pub gam: GamFit,
    /// Whether Wood et al. (2017) covariate discretization was used.
    pub discrete: bool,
    /// Streaming QR chunk size used (when `!discrete`).
    pub chunk_size: usize,
    /// Discretization bin cap used (when `discrete`).
    pub n_discrete_bins: usize,
    /// Final compressed upper-triangular factor $R \in \mathbb{R}^{p \times p}$ ($R^\top R = X^\top W X$).
    #[serde(with = "serde_mat")]
    pub qr_r: Mat<f64>,
}

impl BamFit {
    /// Predict expected mean (`response_scale = true`) or linear predictor (`response_scale = false`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GamFit::predict_spec`].
    pub fn predict_spec(
        &self,
        x_param_new: Option<MatRef<'_, f64>>,
        x_smooth_new: Option<MatRef<'_, f64>>,
        offset_new: Option<&[f64]>,
        response_scale: bool,
    ) -> SoResult<Vec<f64>> {
        self.gam
            .predict_spec(x_param_new, x_smooth_new, offset_new, response_scale)
    }

    /// Evaluate per-smooth additive contributions and exact Bayesian standard errors.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GamFit::predict_terms`].
    pub fn predict_terms(&self, x_smooth_new: MatRef<'_, f64>) -> SoResult<Vec<GamTermPrediction>> {
        self.gam.predict_terms(x_smooth_new)
    }

    /// Convert fitted BAM parameters into a composable [`EstimateVec`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GamFit::to_estimate_vec`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.gam.to_estimate_vec(sample)
    }

    /// Convert fitted BAM parameters into a composable [`EstimateVec`] aligned to explicit [`Rows`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`GamFit::to_estimate_vec_rows`].
    pub fn to_estimate_vec_rows(&self, rows: &Rows) -> SoResult<EstimateVec> {
        self.gam.to_estimate_vec_rows(rows)
    }

    /// Format BAM results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut tbl = self.gam.summary();
        tbl.title = if self.discrete {
            "Big Additive Model (BAM, discrete) Results".to_owned()
        } else {
            "Big Additive Model (BAM, chunked QR) Results".to_owned()
        };
        tbl.metadata
            .push(("Discrete".to_owned(), format!("{}", self.discrete)));
        tbl
    }

    /// Borrow Wood (2013) smooth-term hypothesis tests.
    #[must_use]
    pub fn smooth_tests(&self) -> &[SmoothTestRow] {
        &self.gam.smooth_tests
    }
}

impl Predictable<MatRef<'_, f64>> for BamFit {
    type Output = Vec<f64>;

    fn predict(&self, input: &MatRef<'_, f64>) -> SoResult<Self::Output> {
        Predictable::predict(&self.gam, input)
    }
}

impl TabularFit for BamFit {
    fn model_label(&self) -> String {
        if self.discrete {
            format!(
                "BAM-discrete ({:?}, {:?})",
                self.gam.family, self.gam.method
            )
        } else {
            format!("BAM-QR ({:?}, {:?})", self.gam.family, self.gam.method)
        }
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        self.gam.coefficient_rows()
    }

    fn vcov_kind(&self) -> VcovKind {
        TabularFit::vcov_kind(&self.gam)
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.gam.fit_diagnostics()
    }
}

impl PostEstimable for BamFit {
    fn param_names(&self) -> &[String] {
        PostEstimable::param_names(&self.gam)
    }

    fn param_values(&self) -> &[f64] {
        self.gam.param_values()
    }

    fn param_std_errors(&self) -> &[f64] {
        self.gam.param_std_errors()
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        self.gam.param_vcov_row_major()
    }

    fn residual_df(&self) -> Option<f64> {
        PostEstimable::residual_df(&self.gam)
    }
}

impl HypothesisTarget for BamFit {
    fn param_names(&self) -> &[String] {
        HypothesisTarget::param_names(&self.gam)
    }

    fn params(&self) -> &[f64] {
        HypothesisTarget::params(&self.gam)
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        HypothesisTarget::vcov(&self.gam)
    }

    fn vcov_kind(&self) -> VcovKind {
        HypothesisTarget::vcov_kind(&self.gam)
    }

    fn weight_kind(&self) -> WeightKind {
        HypothesisTarget::weight_kind(&self.gam)
    }

    fn residual_df(&self) -> Option<f64> {
        HypothesisTarget::residual_df(&self.gam)
    }
}

impl SingleIndexPredictor for BamFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        self.gam.eval_link_hyperdual(eta, scale)
    }
}

// ============================================================================
// Discrete Covariate Binning Representation (#131 §3.2)
// ============================================================================

struct DiscretizedSmooth {
    /// Compact bin lookup table $\bar{X}_s \in \mathbb{R}^{B_s \times p_s}$.
    table: Mat<f64>,
    /// Per-observation bin index $k_i^{(s)} \in \{0, \dots, B_s - 1\}$.
    bin_idx: Vec<u32>,
    /// Number of occupied bins $B_s$.
    n_bins: usize,
}

fn bin_1d_values(xs: &[f64], b_max: usize) -> (Vec<f64>, Vec<u32>) {
    let n = xs.len();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    // Fast O(N) early-exit uniqueness check: avoids sorting N=50k+ continuous floats while
    // preserving exact unique-grid parity whenever unique values <= b_max.
    let mut seen_bits: BTreeSet<u64> = BTreeSet::new();
    let mut all_fit = true;
    for &v in xs {
        x_min = x_min.min(v);
        x_max = x_max.max(v);
        if all_fit {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            };
            seen_bits.insert(bits);
            if seen_bits.len() > b_max {
                all_fit = false;
                seen_bits.clear();
            }
        }
    }
    if all_fit {
        let mut uniq: Vec<f64> = seen_bits.into_iter().map(f64::from_bits).collect();
        uniq.sort_by(f64::total_cmp);
        let mut idx = Vec::with_capacity(n);
        for &v in xs {
            let pos = uniq.binary_search_by(|u| u.total_cmp(&v)).unwrap_or(0);
            idx.push(pos as u32);
        }
        return (uniq, idx);
    }

    let span = x_max - x_min;
    if span <= 0.0 {
        return (vec![x_min], vec![0_u32; n]);
    }
    let bm1 = (b_max - 1) as f64;
    let grid: Vec<f64> = (0..b_max)
        .map(|b| x_min + span * (b as f64) / bm1)
        .collect();
    let inv_step = bm1 / span;
    let mut idx = Vec::with_capacity(n);
    for &v in xs {
        let raw = ((v - x_min) * inv_step + 0.5).floor();
        let b = (raw as usize).min(b_max - 1);
        idx.push(b as u32);
    }
    (grid, idx)
}

/// Discretize raw smooth covariates into `B_s <= B_max` occupied bin centers FIRST, then fit
/// the smooth basis ONLY on those `B_s` centers with exact bin-count weights (avoiding full-N
/// basis construction completely for `bam(discrete = true)`!).
fn fit_and_discretize_smooth_term(
    term: &SmoothTerm,
    x_smooth_mat: MatRef<'_, f64>,
    n_discrete_bins: usize,
    tensor_marginal_bins: usize,
) -> SoResult<(FittedSmoothBlock, DiscretizedSmooth)> {
    let n = x_smooth_mat.nrows();
    let d = term.col_indices.len();

    let (grid_mat, bin_idx, n_bins) = if d == 1 {
        let col = term.col_indices[0];
        let xs: Vec<f64> = (0..n).map(|i| x_smooth_mat[(i, col)]).collect();
        let (grid, bin_idx) = bin_1d_values(&xs, n_discrete_bins);
        let b_s = grid.len();
        let mat = Mat::from_fn(b_s, 1, |i, _| grid[i]);
        (mat, bin_idx, b_s)
    } else {
        let m_bins = if d == 2 {
            tensor_marginal_bins
        } else {
            tensor_marginal_bins.min(25)
        };
        let mut grids = Vec::with_capacity(d);
        let mut coord_bins = Vec::with_capacity(d);
        for &col in &term.col_indices {
            let xs: Vec<f64> = (0..n).map(|i| x_smooth_mat[(i, col)]).collect();
            let (g, bi) = bin_1d_values(&xs, m_bins);
            grids.push(g);
            coord_bins.push(bi);
        }
        let mut tuple_map: BTreeMap<Vec<u32>, u32> = BTreeMap::new();
        let mut unique_tuples: Vec<Vec<u32>> = Vec::new();
        let mut bin_idx = Vec::with_capacity(n);
        let mut key = vec![0_u32; d];
        for i in 0..n {
            for (c, cb) in coord_bins.iter().enumerate() {
                key[c] = cb[i];
            }
            if let Some(&id) = tuple_map.get(&key) {
                bin_idx.push(id);
            } else {
                let id = unique_tuples.len() as u32;
                tuple_map.insert(key.clone(), id);
                unique_tuples.push(key.clone());
                bin_idx.push(id);
            }
        }
        let b_s = unique_tuples.len();
        let occ_mat = Mat::from_fn(b_s, d, |b, c| grids[c][unique_tuples[b][c] as usize]);
        (occ_mat, bin_idx, b_s)
    };

    let mut bin_weights = vec![0.0_f64; n_bins];
    for &k in &bin_idx {
        bin_weights[k as usize] += 1.0;
    }

    let (table, blk) = fit_smooth_block_weighted(
        &term.label,
        &term.basis,
        &term.col_indices,
        grid_mat.as_ref(),
        &bin_weights,
        term.scale_penalty,
    )?;

    Ok((
        blk,
        DiscretizedSmooth {
            table,
            bin_idx,
            n_bins,
        },
    ))
}

/// Assemble $(X^\top W X, X^\top W z, z^\top W z)$ in $O(N S + B^2 p)$ using discretized bin tables.
#[allow(
    clippy::too_many_arguments,
    reason = "discretized cross-product assembly"
)]
fn assemble_discrete_cross_products(
    n: usize,
    p_tot: usize,
    has_intercept: bool,
    x_param: Option<MatRef<'_, f64>>,
    disc_smooths: &[DiscretizedSmooth],
    smooth_offsets: &[usize],
    w_vec: &[f64],
    z_vec: &[f64],
) -> SoResult<(Mat<f64>, Vec<f64>, f64)> {
    let n_param_ext = x_param.map_or(0, |xp| xp.ncols());
    let n_param = n_param_ext + usize::from(has_intercept);
    let mut xtwx = Mat::zeros(p_tot, p_tot);
    let mut xtwz = vec![0.0_f64; p_tot];

    let mut ztwz = 0.0_f64;
    for i in 0..n {
        ztwz += w_vec[i] * z_vec[i] * z_vec[i];
    }

    // 1. Parametric-Parametric & Parametric-RHS.
    if n_param == 1 && has_intercept {
        let mut sum_w = 0.0_f64;
        let mut sum_wz = 0.0_f64;
        for i in 0..n {
            let wi = w_vec[i];
            sum_w += wi;
            sum_wz += wi * z_vec[i];
        }
        xtwx[(0, 0)] = sum_w;
        xtwz[0] = sum_wz;
    } else if n_param > 0 {
        let mut row_p = vec![0.0_f64; n_param];
        for i in 0..n {
            let wi = w_vec[i];
            let wzi = wi * z_vec[i];
            let mut c = 0usize;
            if has_intercept {
                row_p[0] = 1.0;
                c = 1;
            }
            if let Some(xp) = x_param {
                for j in 0..n_param_ext {
                    row_p[c + j] = xp[(i, j)];
                }
            }
            for a in 0..n_param {
                xtwz[a] += row_p[a] * wzi;
                let wa = wi * row_p[a];
                for b in a..n_param {
                    xtwx[(a, b)] += wa * row_p[b];
                }
            }
        }
    }

    // 2. Smooth RHS, Smooth-Smooth diagonal blocks, and Parametric-Smooth cross blocks.
    let s_count = disc_smooths.len();
    for s in 0..s_count {
        let ds = &disc_smooths[s];
        let off_s = smooth_offsets[s];
        let p_s = ds.table.ncols();
        let b_s = ds.n_bins;

        let mut omega_s = vec![0.0_f64; b_s];
        let mut u_s = vec![0.0_f64; b_s];
        let mut param_bin = if n_param > 0 {
            Mat::zeros(n_param, b_s)
        } else {
            Mat::zeros(0, 0)
        };

        for i in 0..n {
            let b = ds.bin_idx[i] as usize;
            let wi = w_vec[i];
            omega_s[b] += wi;
            u_s[b] += wi * z_vec[i];
            if n_param > 0 {
                let mut c = 0usize;
                if has_intercept {
                    param_bin[(0, b)] += wi;
                    c = 1;
                }
                if let Some(xp) = x_param {
                    for j in 0..n_param_ext {
                        param_bin[(c + j, b)] += wi * xp[(i, j)];
                    }
                }
            }
        }

        // X_s^T W z = Xbar_s^T u_s
        let rhs_s = mat_vec_mul(ds.table.as_ref().transpose(), &u_s)?;
        xtwz[off_s..(off_s + p_s)].copy_from_slice(&rhs_s[..p_s]);

        // X_s^T W X_s = Xbar_s^T diag(omega_s) Xbar_s
        let wx_s = Mat::from_fn(b_s, p_s, |b, j| omega_s[b] * ds.table[(b, j)]);
        let diag_blk = mat_mul(ds.table.as_ref().transpose(), wx_s.as_ref())?;
        for col in 0..p_s {
            for row in 0..p_s {
                xtwx[(off_s + row, off_s + col)] = diag_blk[(row, col)];
            }
        }

        // Parametric-Smooth cross block: X_param^T W X_s = param_bin * Xbar_s
        if n_param > 0 {
            let cross_ps = mat_mul(param_bin.as_ref(), ds.table.as_ref())?;
            for col in 0..p_s {
                for row in 0..n_param {
                    let v = cross_ps[(row, col)];
                    xtwx[(row, off_s + col)] = v;
                    xtwx[(off_s + col, row)] = v;
                }
            }
        }
    }

    // 3. Smooth-Smooth off-diagonal blocks (s < t) via contingency weights W_{s,t}.
    for s in 0..s_count {
        let ds = &disc_smooths[s];
        let off_s = smooth_offsets[s];
        let p_s = ds.table.ncols();
        let b_s = ds.n_bins;
        for t in (s + 1)..s_count {
            let dt = &disc_smooths[t];
            let off_t = smooth_offsets[t];
            let p_t = dt.table.ncols();
            let b_t = dt.n_bins;

            let cross_st = if b_s.saturating_mul(b_t) <= (n / 2).min(2_000_000) {
                let mut w_st = Mat::zeros(b_s, b_t);
                for i in 0..n {
                    let bs = ds.bin_idx[i] as usize;
                    let bt = dt.bin_idx[i] as usize;
                    w_st[(bs, bt)] += w_vec[i];
                }
                let wx_t = mat_mul(w_st.as_ref(), dt.table.as_ref())?;
                mat_mul(ds.table.as_ref().transpose(), wx_t.as_ref())?
            } else {
                // Direct cache-resident O(N * p_t) row-major accumulation into B_s x p_t
                // avoids allocating a sparse B_s x B_t contingency matrix (e.g. 1000x1000 = 8 MB).
                let mut dt_rm = vec![0.0_f64; b_t * p_t];
                for b in 0..b_t {
                    let off = b * p_t;
                    for col in 0..p_t {
                        dt_rm[off + col] = dt.table[(b, col)];
                    }
                }
                let mut wx_t_rm = vec![0.0_f64; b_s * p_t];
                for i in 0..n {
                    let bs = ds.bin_idx[i] as usize;
                    let bt = dt.bin_idx[i] as usize;
                    let wi = w_vec[i];
                    let dst = &mut wx_t_rm[bs * p_t..(bs + 1) * p_t];
                    let src = &dt_rm[bt * p_t..(bt + 1) * p_t];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += wi * s;
                    }
                }
                let wx_t = Mat::from_fn(b_s, p_t, |r, c| wx_t_rm[r * p_t + c]);
                mat_mul(ds.table.as_ref().transpose(), wx_t.as_ref())?
            };

            for col in 0..p_t {
                for row in 0..p_s {
                    let v = cross_st[(row, col)];
                    xtwx[(off_s + row, off_t + col)] = v;
                    xtwx[(off_t + col, off_s + row)] = v;
                }
            }
        }
    }

    symmetrize(&mut xtwx)?;
    Ok((xtwx, xtwz, ztwz))
}

/// Convert assembled $(X^\top W X, X^\top W z, z^\top W z)$ into [`GaussianSufficientStats`]
/// by factoring $X^\top W X = R^\top R$.
fn sufficient_stats_from_gram(
    n: usize,
    xtwx: Mat<f64>,
    xtwz: Vec<f64>,
    ztwz: f64,
    sum_log_w: f64,
) -> SoResult<GaussianSufficientStats> {
    let p = xtwx.nrows();
    let (r_mat, f_vec) = match cholesky_with_jitter(xtwx.as_ref(), 0.0) {
        Ok(chol) => {
            let l = chol.lower_factor();
            let mut f = xtwz.clone();
            so_linalg::solve_lower_in_place(l, &mut f)?;
            (l.transpose().to_owned_mat(), f)
        }
        Err(_) => {
            let eig = SymEigSolver::factor_with_par(xtwx.as_ref(), Par::Seq)?;
            let vals = eig.eigenvalues();
            let vecs = eig.eigenvectors();
            let max_ev = vals.last().copied().unwrap_or(0.0);
            let floor = (p as f64) * 1e-12 * max_ev;
            let mut r = Mat::zeros(p, p);
            let mut f = vec![0.0_f64; p];
            let vt_rhs = mat_vec_mul(vecs.transpose(), &xtwz)?;
            for k in 0..p {
                if vals[k] > floor {
                    let s = vals[k].sqrt();
                    f[k] = vt_rhs[k] / s;
                    for j in 0..p {
                        r[(k, j)] = s * vecs[(j, k)];
                    }
                }
            }
            (r, f)
        }
    };
    let f_sq: f64 = f_vec.iter().map(|&v| v * v).sum();
    let rho_perp_sq = (ztwz - f_sq).max(0.0);
    Ok(GaussianSufficientStats {
        n,
        p,
        xtx: xtwx,
        xty: xtwz,
        f_vec,
        r_mat,
        rho_perp_sq,
        sum_log_w0: sum_log_w,
    })
}

/// Evaluate linear predictor $\eta$ in $O(N S)$ via discretized lookup tables.
fn eval_eta_discrete(
    n: usize,
    has_intercept: bool,
    x_param: Option<MatRef<'_, f64>>,
    disc_smooths: &[DiscretizedSmooth],
    smooth_offsets: &[usize],
    beta: &[f64],
    offset: &[f64],
) -> SoResult<Vec<f64>> {
    let mut eta = offset.to_vec();
    let mut p_off = 0usize;
    if has_intercept {
        let b0 = beta[0];
        for e in &mut eta {
            *e += b0;
        }
        p_off = 1;
    }
    if let Some(xp) = x_param {
        let k_ext = xp.ncols();
        if k_ext > 0 {
            mat_vec_update(1.0, &mut eta, 1.0, xp, &beta[p_off..p_off + k_ext])?;
        }
    }
    for (ds, &off) in disc_smooths.iter().zip(smooth_offsets.iter()) {
        let p_s = ds.table.ncols();
        let eta_bar = mat_vec_mul(ds.table.as_ref(), &beta[off..off + p_s])?;
        for (i, &b) in ds.bin_idx.iter().enumerate() {
            eta[i] += eta_bar[b as usize];
        }
    }
    debug_assert_eq!(eta.len(), n);
    Ok(eta)
}

// ============================================================================
// Streaming Chunked Triangular QR Pass (#131 §3.1)
// ============================================================================

/// Evaluate a chunk `[start..end)` of the weighted augmented panel
/// $\tilde{P}_c = \operatorname{diag}(\sqrt{w_c}) [X_c, z_c]$ without materializing full $N \times p$.
#[allow(
    clippy::too_many_arguments,
    reason = "out-of-core chunked panel builder"
)]
fn build_weighted_chunk_panel(
    start: usize,
    end: usize,
    p_tot: usize,
    has_intercept: bool,
    x_param: Option<MatRef<'_, f64>>,
    x_smooth_mat: Option<MatRef<'_, f64>>,
    smooth_blocks: &[FittedSmoothBlock],
    smooth_offsets: &[usize],
    w_vec: &[f64],
    z_vec: &[f64],
) -> SoResult<Mat<f64>> {
    let m = end - start;
    let mut panel = Mat::zeros(m, p_tot + 1);
    let sw: Vec<f64> = w_vec[start..end].iter().map(|&w| w.sqrt()).collect();

    let mut col_cur = 0usize;
    if has_intercept {
        for r in 0..m {
            panel[(r, 0)] = sw[r];
        }
        col_cur = 1;
    }
    if let Some(xp) = x_param {
        let xp_c = xp.subrows(start, m).map_err(map_error)?;
        for j in 0..xp_c.ncols() {
            for r in 0..m {
                panel[(r, col_cur + j)] = sw[r] * xp_c[(r, j)];
            }
        }
    }
    if let Some(xs) = x_smooth_mat {
        let xs_c = xs.subrows(start, m).map_err(map_error)?;
        for (blk, &off) in smooth_blocks.iter().zip(smooth_offsets.iter()) {
            let x_sub = gather_columns(xs_c, &blk.col_indices)?;
            let b_c = blk.kind.eval(x_sub.as_ref())?;
            for j in 0..blk.n_cols {
                for r in 0..m {
                    panel[(r, off + j)] = sw[r] * b_c[(r, j)];
                }
            }
        }
    }
    for r in 0..m {
        panel[(r, p_tot)] = sw[r] * z_vec[start + r];
    }
    Ok(panel)
}

/// Deterministic chunked triangular QR pass over `0..N` using
/// `update_triangular_qr_panel_in_place` + tree-reduction `merge_triangular_qr_into`.
#[allow(
    clippy::too_many_arguments,
    reason = "streaming chunked triangular QR pass"
)]
fn streaming_chunked_qr(
    n: usize,
    p_tot: usize,
    chunk_size: usize,
    has_intercept: bool,
    x_param: Option<MatRef<'_, f64>>,
    x_smooth_mat: Option<MatRef<'_, f64>>,
    smooth_blocks: &[FittedSmoothBlock],
    smooth_offsets: &[usize],
    w_vec: &[f64],
    z_vec: &[f64],
) -> SoResult<Mat<f64>> {
    let k = p_tot + 1;
    let ranges: Vec<(usize, usize)> = (0..n)
        .step_by(chunk_size)
        .map(|s| (s, (s + chunk_size).min(n)))
        .collect();

    let use_par = ranges.len() >= 2
        && n >= 4096
        && get_global_parallelism() != Par::Seq
        && rayon::current_thread_index().is_none();

    let chunk_rs: Vec<Mat<f64>> = if use_par {
        ranges
            .par_iter()
            .map(|&(start, end)| -> SoResult<Mat<f64>> {
                let panel = build_weighted_chunk_panel(
                    start,
                    end,
                    p_tot,
                    has_intercept,
                    x_param,
                    x_smooth_mat,
                    smooth_blocks,
                    smooth_offsets,
                    w_vec,
                    z_vec,
                )?;
                let mut r_loc = Mat::zeros(k, k);
                let ws_bytes =
                    triangular_qr_panel_workspace_bytes(end - start, k).map_err(map_error)?;
                let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
                update_triangular_qr_panel_in_place(r_loc.as_mut(), panel.as_ref(), &mut ws)
                    .map_err(map_error)?;
                Ok(r_loc)
            })
            .collect::<SoResult<Vec<_>>>()?
    } else {
        let mut r_acc = Mat::zeros(k, k);
        let max_c = chunk_size.min(n);
        let ws_bytes = triangular_qr_panel_workspace_bytes(max_c, k).map_err(map_error)?;
        let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
        for &(start, end) in &ranges {
            let panel = build_weighted_chunk_panel(
                start,
                end,
                p_tot,
                has_intercept,
                x_param,
                x_smooth_mat,
                smooth_blocks,
                smooth_offsets,
                w_vec,
                z_vec,
            )?;
            update_triangular_qr_panel_in_place(r_acc.as_mut(), panel.as_ref(), &mut ws)
                .map_err(map_error)?;
        }
        return Ok(r_acc);
    };

    // Deterministic tree-reduction in chunk-index order via `merge_triangular_qr_into`.
    let merge_bytes = triangular_qr_merge_workspace_bytes(k).map_err(map_error)?;
    let mut merge_ws = Workspace::with_capacity_bytes(merge_bytes).map_err(map_error)?;
    let mut cur = chunk_rs;
    while cur.len() > 1 {
        let mut next = Vec::with_capacity(cur.len().div_ceil(2));
        let mut idx = 0usize;
        while idx < cur.len() {
            if idx + 1 < cur.len() {
                let mut r_out = Mat::zeros(k, k);
                merge_triangular_qr_into(
                    cur[idx].as_ref(),
                    cur[idx + 1].as_ref(),
                    r_out.as_mut(),
                    &mut merge_ws,
                )
                .map_err(map_error)?;
                next.push(r_out);
                idx += 2;
            } else {
                next.push(cur[idx].clone());
                idx += 1;
            }
        }
        cur = next;
    }
    cur.into_iter().next().ok_or_else(|| {
        SoError::InvalidInput("streaming_chunked_qr received empty chunk sequence".to_owned())
    })
}

/// Evaluate linear predictor $\eta = o + X \beta$ in streaming chunks without materializing $X$.
#[allow(
    clippy::too_many_arguments,
    reason = "chunked streaming eta evaluation"
)]
fn eval_eta_chunked(
    n: usize,
    chunk_size: usize,
    has_intercept: bool,
    x_param: Option<MatRef<'_, f64>>,
    x_smooth_mat: Option<MatRef<'_, f64>>,
    smooth_blocks: &[FittedSmoothBlock],
    smooth_offsets: &[usize],
    beta: &[f64],
    offset: &[f64],
) -> SoResult<Vec<f64>> {
    let mut eta = offset.to_vec();
    let n_param_ext = x_param.map_or(0, |xp| xp.ncols());
    let p_off = usize::from(has_intercept);

    for start in (0..n).step_by(chunk_size) {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let eta_slice = &mut eta[start..end];
        if has_intercept {
            let b0 = beta[0];
            for e in eta_slice.iter_mut() {
                *e += b0;
            }
        }
        if let Some(xp) = x_param
            && n_param_ext > 0
        {
            let xp_c = xp.subrows(start, m).map_err(map_error)?;
            mat_vec_update(1.0, eta_slice, 1.0, xp_c, &beta[p_off..p_off + n_param_ext])?;
        }
        if let Some(xs) = x_smooth_mat {
            let xs_c = xs.subrows(start, m).map_err(map_error)?;
            for (blk, &off) in smooth_blocks.iter().zip(smooth_offsets.iter()) {
                let x_sub = gather_columns(xs_c, &blk.col_indices)?;
                let b_c = blk.kind.eval(x_sub.as_ref())?;
                mat_vec_update(
                    1.0,
                    eta_slice,
                    1.0,
                    b_c.as_ref(),
                    &beta[off..off + blk.n_cols],
                )?;
            }
        }
    }
    Ok(eta)
}

/// Compute unweighted smooth Gram matrices $X_s^\top X_s$ without materializing full $N \times p$.
fn compute_smooth_r_factors_bam(
    n: usize,
    chunk_size: usize,
    x_smooth_mat: Option<MatRef<'_, f64>>,
    smooth_blocks: &[FittedSmoothBlock],
    disc_smooths: Option<&[DiscretizedSmooth]>,
) -> SoResult<Vec<Mat<f64>>> {
    let mut r_factors = Vec::with_capacity(smooth_blocks.len());
    if let Some(d_list) = disc_smooths {
        for ds in d_list {
            let b_s = ds.n_bins;
            let p_s = ds.table.ncols();
            let mut counts = vec![0.0_f64; b_s];
            for &k in &ds.bin_idx {
                counts[k as usize] += 1.0;
            }
            let wx = Mat::from_fn(b_s, p_s, |b, j| counts[b] * ds.table[(b, j)]);
            let mut gram = mat_mul(ds.table.as_ref().transpose(), wx.as_ref())?;
            symmetrize(&mut gram)?;
            r_factors.push(r_factor_from_gram(gram.as_ref())?);
        }
    } else if let Some(xs) = x_smooth_mat {
        for blk in smooth_blocks {
            let w = blk.n_cols;
            let mut r_loc = Mat::zeros(w, w);
            let max_c = chunk_size.min(n);
            let ws_bytes = triangular_qr_panel_workspace_bytes(max_c, w).map_err(map_error)?;
            let mut ws = Workspace::with_capacity_bytes(ws_bytes).map_err(map_error)?;
            for start in (0..n).step_by(chunk_size) {
                let end = (start + chunk_size).min(n);
                let xs_c = xs.subrows(start, end - start).map_err(map_error)?;
                let x_sub = gather_columns(xs_c, &blk.col_indices)?;
                let b_c = blk.kind.eval(x_sub.as_ref())?;
                update_triangular_qr_panel_in_place(r_loc.as_mut(), b_c.as_ref(), &mut ws)
                    .map_err(map_error)?;
            }
            r_factors.push(r_loc);
        }
    }
    Ok(r_factors)
}

// ============================================================================
// BamModel Entry Point
// ============================================================================

/// Out-of-core Big Additive Model (`mgcv::bam`) supporting chunked triangular QR (`discrete = false`)
/// and Wood et al. (2017) covariate discretization (`discrete = true`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BamModel;

impl BamModel {
    /// Fit a Big Additive Model using either streaming chunked triangular QR (`config.discrete = false`)
    /// or discretized binned cross-products (`config.discrete = true`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid configuration, dimension mismatch, non-finite inputs, or
    /// numerical instability.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches blueprint 2A BamModel::fit_spec signature"
    )]
    pub fn fit_spec(
        x_param: Option<MatRef<'_, f64>>,
        x_smooth_mat: Option<MatRef<'_, f64>>,
        smooth_terms: &[SmoothTerm],
        y: &[f64],
        family: GlmFamily,
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        config: &BamConfig,
    ) -> SoResult<BamFit> {
        validate_non_empty("BamModel::fit_spec", y)?;
        let n = y.len();
        validate_finite_slice("y", y)?;
        family.validate()?;
        family.validate_response(y)?;
        config.validate()?;
        let spec = &config.spec;
        let link = spec.link.unwrap_or_else(|| family.default_link());
        link.validate()?;

        if x_param.is_none() && smooth_terms.is_empty() && !spec.include_intercept {
            return Err(SoError::InvalidInput(
                "BamModel::fit_spec requires at least an intercept, parametric design, or smooth term".to_owned(),
            ));
        }
        if let Some(xp) = x_param {
            validate_finite_mat("x_param", xp)?;
            if xp.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "BamModel::fit_spec x_param rows".to_owned(),
                    expected: n,
                    actual: xp.nrows(),
                });
            }
        }
        if !smooth_terms.is_empty() {
            let Some(xs) = x_smooth_mat else {
                return Err(SoError::InvalidInput(
                    "BamModel::fit_spec requires x_smooth_mat when smooth_terms is non-empty"
                        .to_owned(),
                ));
            };
            validate_finite_mat("x_smooth_mat", xs)?;
            if xs.nrows() != n {
                return Err(SoError::DimensionMismatch {
                    context: "BamModel::fit_spec x_smooth_mat rows".to_owned(),
                    expected: n,
                    actual: xs.nrows(),
                });
            }
        }

        let w0: Vec<f64> = match weights {
            Some(w) => {
                if w.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "BamModel::fit_spec weights".to_owned(),
                        expected: n,
                        actual: w.len(),
                    });
                }
                for &wi in w {
                    validate_positive("weights", wi)?;
                }
                w.to_vec()
            }
            None => vec![1.0_f64; n],
        };
        let off_vec: Vec<f64> = match offset {
            Some(o) => {
                if o.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "BamModel::fit_spec offset".to_owned(),
                        expected: n,
                        actual: o.len(),
                    });
                }
                validate_finite_slice("offset", o)?;
                o.to_vec()
            }
            None => vec![0.0_f64; n],
        };

        // 1. Setup parametric names and smooth basis blocks (discarding full n x p_s design!).
        let n_param_ext = x_param.map_or(0, |xp| xp.ncols());
        let n_param = n_param_ext + usize::from(spec.include_intercept);
        let mut param_names = Vec::new();
        if spec.include_intercept {
            param_names.push("(Intercept)".to_owned());
        }
        if let Some(ref pnames) = spec.param_names {
            if pnames.len() != n_param_ext {
                return Err(SoError::DimensionMismatch {
                    context: "BamConfig::spec::param_names".to_owned(),
                    expected: n_param_ext,
                    actual: pnames.len(),
                });
            }
            param_names.extend(pnames.iter().cloned());
        } else {
            for j in 0..n_param_ext {
                param_names.push(format!("x{j}"));
            }
        }

        let mut smooth_blocks: Vec<FittedSmoothBlock> = Vec::with_capacity(smooth_terms.len());
        let mut smooth_offsets: Vec<usize> = Vec::with_capacity(smooth_terms.len());
        let mut penalty_blocks: Vec<PenaltyBlock> = Vec::with_capacity(smooth_terms.len());
        let mut disc_list_opt: Option<Vec<DiscretizedSmooth>> = if config.discrete {
            Some(Vec::with_capacity(smooth_terms.len()))
        } else {
            None
        };
        let mut p_tot = n_param;
        let mut m_pen = 0usize;

        if let Some(xs_mat) = x_smooth_mat {
            for term in smooth_terms {
                let blk = if let Some(ref mut d_list) = disc_list_opt {
                    // Discretize FIRST, then build basis ONLY on B <= n_discrete_bins bin centers!
                    let (blk, ds) = fit_and_discretize_smooth_term(
                        term,
                        xs_mat,
                        config.n_discrete_bins,
                        config.tensor_marginal_bins,
                    )?;
                    d_list.push(ds);
                    blk
                } else {
                    let x_sub = gather_columns(xs_mat, &term.col_indices)?;
                    let (_discard_full, blk) = fit_smooth_block(
                        &term.label,
                        &term.basis,
                        &term.col_indices,
                        x_sub.as_ref(),
                        term.scale_penalty,
                    )?;
                    blk
                };
                let w = blk.n_cols;
                let pen_indices: Vec<usize> = (m_pen..m_pen + blk.penalties.len()).collect();
                m_pen += blk.penalties.len();
                let p_blk = PenaltyBlock::new(p_tot, w, pen_indices, blk.penalties.clone())?;
                for c in 0..w {
                    param_names.push(format!("{}.{c}", blk.label));
                }
                smooth_offsets.push(p_tot);
                p_tot += w;
                smooth_blocks.push(blk);
                penalty_blocks.push(p_blk);
            }
        }

        if let Some(ref lams) = spec.lambdas
            && lams.len() != m_pen
        {
            return Err(SoError::DimensionMismatch {
                context: "BamConfig::spec::lambdas".to_owned(),
                expected: m_pen,
                actual: lams.len(),
            });
        }
        if spec.method == GamSmoothingMethod::Fixed && m_pen > 0 && spec.lambdas.is_none() {
            return Err(SoError::InvalidInput(
                "GamSmoothingMethod::Fixed requires explicit lambdas".to_owned(),
            ));
        }

        let disc_smooths = disc_list_opt;

        let (u_plus, m0) = assemble_u_plus(p_tot, &penalty_blocks);
        let warm_rho: Option<Vec<f64>> = spec
            .lambdas
            .as_ref()
            .map(|lams| lams.iter().map(|&l| l.max(1e-16).ln()).collect());
        let is_gauss_id = family == GlmFamily::Gaussian && link == GlmLink::Identity;

        let build_working_stats =
            |w_cur: &[f64], z_cur: &[f64]| -> SoResult<GaussianSufficientStats> {
                let sum_log_w: f64 = w_cur.iter().map(|&wi| wi.max(1e-300).ln()).sum();
                if let Some(ref d_list) = disc_smooths {
                    let (xtwx, xtwz, ztwz) = assemble_discrete_cross_products(
                        n,
                        p_tot,
                        spec.include_intercept,
                        x_param,
                        d_list,
                        &smooth_offsets,
                        w_cur,
                        z_cur,
                    )?;
                    sufficient_stats_from_gram(n, xtwx, xtwz, ztwz, sum_log_w)
                } else {
                    let r_aug = streaming_chunked_qr(
                        n,
                        p_tot,
                        config.chunk_size,
                        spec.include_intercept,
                        x_param,
                        x_smooth_mat,
                        &smooth_blocks,
                        &smooth_offsets,
                        w_cur,
                        z_cur,
                    )?;
                    let r_mat = r_aug
                        .as_ref()
                        .submatrix(0, 0, p_tot, p_tot)
                        .map_err(map_error)?
                        .to_owned_mat();
                    let f_vec: Vec<f64> = (0..p_tot).map(|i| r_aug[(i, p_tot)]).collect();
                    let rho_perp = r_aug[(p_tot, p_tot)];
                    let mut xtx = mat_mul(r_mat.as_ref().transpose(), r_mat.as_ref())?;
                    symmetrize(&mut xtx)?;
                    let xty = mat_vec_mul(r_mat.as_ref().transpose(), &f_vec)?;
                    Ok(GaussianSufficientStats {
                        n,
                        p: p_tot,
                        xtx,
                        xty,
                        f_vec,
                        r_mat,
                        rho_perp_sq: rho_perp * rho_perp,
                        sum_log_w0: sum_log_w,
                    })
                }
            };

        let eval_eta = |beta_v: &[f64]| -> SoResult<Vec<f64>> {
            if let Some(ref d_list) = disc_smooths {
                eval_eta_discrete(
                    n,
                    spec.include_intercept,
                    x_param,
                    d_list,
                    &smooth_offsets,
                    beta_v,
                    &off_vec,
                )
            } else {
                eval_eta_chunked(
                    n,
                    config.chunk_size,
                    spec.include_intercept,
                    x_param,
                    x_smooth_mat,
                    &smooth_blocks,
                    &smooth_offsets,
                    beta_v,
                    &off_vec,
                )
            }
        };

        // 3. Solve Gaussian+Identity in ONE pass, or Non-Gaussian via Wood et al. (2015) fREML PIRLS.
        let (
            lambdas,
            beta,
            eta,
            mu,
            deviance,
            xtwx,
            h_inv,
            qr_r,
            reml_score,
            ml_score,
            converged,
            iterations,
        ) = if is_gauss_id {
            let y_adj: Vec<f64> = y
                .iter()
                .zip(off_vec.iter())
                .map(|(&yi, &oi)| yi - oi)
                .collect();
            let stats = build_working_stats(&w0, &y_adj)?;
            let (opt_rho, ev) = optimize_gaussian_smoothing(
                &stats,
                &penalty_blocks,
                u_plus.as_ref(),
                m0,
                m_pen,
                spec.method,
                warm_rho.as_deref(),
            )?;
            let lams = if spec.method == GamSmoothingMethod::Fixed {
                spec.lambdas.clone().unwrap_or_default()
            } else {
                opt_rho.iter().map(|&r| r.exp()).collect()
            };
            let eta_v = eval_eta_chunked(
                n,
                config.chunk_size,
                spec.include_intercept,
                x_param,
                x_smooth_mat,
                &smooth_blocks,
                &smooth_offsets,
                &ev.beta,
                &off_vec,
            )?;
            let mu_v = eta_v.clone();
            let dev: f64 = y
                .iter()
                .zip(mu_v.iter())
                .zip(w0.iter())
                .map(|((&yi, &mi), &wi)| wi * (yi - mi) * (yi - mi))
                .sum();
            let reml_sc = (spec.method == GamSmoothingMethod::Reml).then_some(ev.score);
            let ml_sc = (spec.method == GamSmoothingMethod::Ml).then_some(ev.score);
            (
                lams,
                ev.beta,
                eta_v,
                mu_v,
                dev,
                stats.xtx,
                ev.h_inv,
                stats.r_mat,
                reml_sc,
                ml_sc,
                true,
                1usize,
            )
        } else {
            // Non-Gaussian fREML interleaved PIRLS + smoothing optimization.
            let mu0 = family.initial_mu(y);
            let mu_bar = mu0.iter().sum::<f64>() / (n as f64);
            let mut beta = vec![0.0_f64; p_tot];
            if spec.include_intercept && p_tot > 0 {
                beta[0] = link.link(mu_bar);
            }
            let mut eta = eval_eta(&beta)?;
            let mut cur_rho = warm_rho.unwrap_or_else(|| vec![0.0_f64; m_pen]);
            let mut last_stats: Option<GaussianSufficientStats> = None;
            let mut last_h_inv = Mat::zeros(p_tot, p_tot);
            let mut last_score = 0.0_f64;
            let mut converged = false;
            let mut iterations = 0usize;

            let mut w_cur = vec![0.0_f64; n];
            let mut z_cur = vec![0.0_f64; n];

            for iter in 0..spec.max_iter {
                iterations = iter + 1;
                for i in 0..n {
                    let ei = eta[i];
                    let mi = link.inv_link(ei);
                    let dmu = link.dmu_deta(ei);
                    let var = family.variance(mi).max(1e-15);
                    let wi = (w0[i] * (dmu * dmu) / var).max(1e-12);
                    let dmu_safe = if dmu.abs() < 1e-12 {
                        1e-12_f64.copysign(dmu)
                    } else {
                        dmu
                    };
                    w_cur[i] = wi;
                    z_cur[i] = (ei - off_vec[i]) + (y[i] - mi) / dmu_safe;
                }

                let stats = build_working_stats(&w_cur, &z_cur)?;
                let (next_rho, ev) = if spec.method == GamSmoothingMethod::Fixed || m_pen == 0 {
                    let ev = eval_gaussian_criterion(
                        &stats,
                        &penalty_blocks,
                        u_plus.as_ref(),
                        m0,
                        &cur_rho,
                        spec.method,
                        false,
                        false,
                    )?;
                    (cur_rho.clone(), ev)
                } else {
                    optimize_gaussian_smoothing(
                        &stats,
                        &penalty_blocks,
                        u_plus.as_ref(),
                        m0,
                        m_pen,
                        spec.method,
                        Some(&cur_rho),
                    )?
                };

                // Damped beta update if needed to preserve valid eta domain.
                let mut step = 1.0_f64;
                let mut accepted_beta = None;
                let mut accepted_eta = None;
                for _ in 0..16 {
                    let b_try: Vec<f64> = beta
                        .iter()
                        .zip(ev.beta.iter())
                        .map(|(&bo, &bn)| bo + step * (bn - bo))
                        .collect();
                    let e_try = eval_eta(&b_try)?;
                    if e_try.iter().all(|&e| link.is_valid_eta_for(family, e)) {
                        accepted_beta = Some(b_try);
                        accepted_eta = Some(e_try);
                        break;
                    }
                    step *= 0.5;
                }
                let b_next = accepted_beta.unwrap_or_else(|| ev.beta.clone());
                let e_next = match accepted_eta {
                    Some(e) => e,
                    None => eval_eta(&b_next)?,
                };

                let max_db = b_next
                    .iter()
                    .zip(beta.iter())
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                let b_scale = b_next.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
                let max_dr = next_rho
                    .iter()
                    .zip(cur_rho.iter())
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));

                beta = b_next;
                eta = e_next;
                cur_rho = next_rho;
                last_h_inv = ev.h_inv;
                last_score = ev.score;
                last_stats = Some(stats);

                if iter >= 1 && max_db <= spec.tol * b_scale && max_dr <= 1e-4 {
                    converged = true;
                    break;
                }
            }

            let stats_final = last_stats.ok_or_else(|| {
                SoError::NumericalInstability(
                    "BamModel fREML did not execute any iteration".to_owned(),
                )
            })?;
            let lams = if spec.method == GamSmoothingMethod::Fixed {
                spec.lambdas.clone().unwrap_or_default()
            } else {
                cur_rho.iter().map(|&r| r.exp()).collect()
            };
            let eta_final = eval_eta_chunked(
                n,
                config.chunk_size,
                spec.include_intercept,
                x_param,
                x_smooth_mat,
                &smooth_blocks,
                &smooth_offsets,
                &beta,
                &off_vec,
            )?;
            let mu_v: Vec<f64> = eta_final.iter().map(|&e| link.inv_link(e)).collect();
            let dev: f64 = y
                .iter()
                .zip(mu_v.iter())
                .zip(w0.iter())
                .map(|((&yi, &mi), &wi)| wi * family.unit_deviance(yi, mi))
                .sum();
            let reml_sc = (spec.method == GamSmoothingMethod::Reml).then_some(last_score);
            let ml_sc = (spec.method == GamSmoothingMethod::Ml).then_some(last_score);
            (
                lams,
                beta,
                eta_final,
                mu_v,
                dev,
                stats_final.xtx,
                last_h_inv,
                stats_final.r_mat,
                reml_sc,
                ml_sc,
                converged,
                iterations,
            )
        };

        // 4. Post-fit covariances, EDF/EDF1, Wood (2013) smooth tests, and optional unit influence.
        let smooth_labels: Vec<String> = smooth_blocks.iter().map(|b| b.label.clone()).collect();
        let smooth_widths: Vec<usize> = smooth_blocks.iter().map(|b| b.n_cols).collect();
        let smooth_r_factors = compute_smooth_r_factors_bam(
            n,
            config.chunk_size,
            x_smooth_mat,
            &smooth_blocks,
            disc_smooths.as_deref(),
        )?;
        let post = compute_post_fit_stats(
            n,
            y,
            &mu,
            &w0,
            &beta,
            xtwx.as_ref(),
            h_inv.as_ref(),
            family,
            &smooth_labels,
            &smooth_offsets,
            &smooth_widths,
            &smooth_r_factors,
        )?;

        let nf = n as f64;
        let denom = (nf - post.edf_total).max(1e-6);
        let gcv = deviance * ((nf / denom) / denom);
        let ubre = deviance / nf + 2.0 * post.edf_total / nf - 1.0;
        let intercept = if spec.include_intercept && !beta.is_empty() {
            beta[0]
        } else {
            0.0
        };
        let mut smooth_coefs = Vec::with_capacity(smooth_blocks.len());
        for (blk, &off) in smooth_blocks.iter().zip(smooth_offsets.iter()) {
            smooth_coefs.push(beta[off..off + blk.n_cols].to_vec());
        }
        let std_errors = std_errors_from_vcov(post.vcov_beta.as_ref());
        let residuals: Vec<f64> = y.iter().zip(mu.iter()).map(|(&yi, &mi)| yi - mi).collect();

        // Compute unit influence only when n * p_tot <= 4_000_000 so N=100k BAM stays O(Cp) memory!
        let unit_influence = if n.saturating_mul(p_tot) <= 4_000_000 {
            let mut infl = Mat::zeros(n, p_tot);
            for start in (0..n).step_by(config.chunk_size) {
                let end = (start + config.chunk_size).min(n);
                let m = end - start;
                let mut x_c = Mat::zeros(m, p_tot);
                let mut col_cur = 0usize;
                if spec.include_intercept {
                    for r in 0..m {
                        x_c[(r, 0)] = 1.0;
                    }
                    col_cur = 1;
                }
                if let Some(xp) = x_param {
                    let xp_c = xp.subrows(start, m).map_err(map_error)?;
                    for j in 0..n_param_ext {
                        for r in 0..m {
                            x_c[(r, col_cur + j)] = xp_c[(r, j)];
                        }
                    }
                }
                if let Some(ref d_list) = disc_smooths {
                    for (ds, &off) in d_list.iter().zip(smooth_offsets.iter()) {
                        for j in 0..ds.table.ncols() {
                            for r in 0..m {
                                let b = ds.bin_idx[start + r] as usize;
                                x_c[(r, off + j)] = ds.table[(b, j)];
                            }
                        }
                    }
                } else if let Some(xs) = x_smooth_mat {
                    let xs_c = xs.subrows(start, m).map_err(map_error)?;
                    for (blk, &off) in smooth_blocks.iter().zip(smooth_offsets.iter()) {
                        let x_sub = gather_columns(xs_c, &blk.col_indices)?;
                        let b_c = blk.kind.eval(x_sub.as_ref())?;
                        for j in 0..blk.n_cols {
                            for r in 0..m {
                                x_c[(r, off + j)] = b_c[(r, j)];
                            }
                        }
                    }
                }
                let x_hinv = mat_mul(x_c.as_ref(), h_inv.as_ref())?;
                let mut sc_chunk = vec![0.0_f64; m];
                for (r, slot) in sc_chunk.iter_mut().enumerate() {
                    let i = start + r;
                    let dmu = link.dmu_deta(eta[i]);
                    let var = family.variance(mu[i]).max(1e-15);
                    *slot = w0[i] * (y[i] - mu[i]) * (dmu / var);
                }
                for j in 0..p_tot {
                    for r in 0..m {
                        infl[(start + r, j)] = sc_chunk[r] * x_hinv[(r, j)];
                    }
                }
            }
            Some(infl)
        } else {
            None
        };

        let gam = GamFit {
            family,
            link,
            intercept,
            smooth_coefs,
            bases: Vec::new(),
            basis_col_means: Vec::new(),
            lambdas,
            edf_total: post.edf_total,
            edf_per_smooth: post.edf_per_smooth,
            fitted: mu,
            eta,
            deviance,
            gcv,
            converged,
            iterations,
            method: spec.method,
            scale: post.scale,
            reml_score,
            ml_score,
            ubre,
            n_obs: n,
            n_param,
            n_param_external: n_param_ext,
            has_intercept: spec.include_intercept,
            coefficients: beta,
            param_names,
            std_errors,
            vcov_beta: post.vcov_beta,
            vcov_freq: post.vcov_freq,
            smooth_blocks,
            smooth_offsets,
            edf1_per_smooth: post.edf1_per_smooth,
            smooth_tests: post.smooth_tests,
            residuals,
            alpha: spec.alpha,
            unit_influence,
        };

        Ok(BamFit {
            gam,
            discrete: config.discrete,
            chunk_size: config.chunk_size,
            n_discrete_bins: config.n_discrete_bins,
            qr_r,
        })
    }
}
