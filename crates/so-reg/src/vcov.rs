//! Unified sandwich, heteroskedasticity-consistent (HC0–HC4), HAC (Newey–West / Andrews),
//! one-way and multi-way cluster-robust (Cameron–Gelbach–Miller), Driscoll–Kraay,
//! Bell–McCaffrey CR2 with Satterthwaite degrees of freedom, and fast wild cluster bootstrap
//! covariance and inference engine.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    HacKernel, SoError, SoResult, SoRng, VcovKind, validate_finite_slice, validate_non_empty,
};
use so_infer::hac_kernel_weight;
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, ProductWorkspace, SymEigSolver, axpy, col_ref_from_slice,
    col_to_vec, dot, group_sum_rows, group_sum_rows_coded, inf_norm, l2_norm, mat_axpy_in_place,
    mat_mul, mat_mul_t, mat_scal_in_place, mat_vec_mul, mat_vec_mul_into, pow2_exponent,
    scale_by_pow2_exp, syr_into, validate_finite_mat, weighted_l2_norm,
};

use crate::utils::{
    factor_equilibrated_qr_mat, safe_gram_xtx, serde_mat, std_errors_from_vcov, symmetrize,
    validate_xy,
};

/// Grouping and dependence structure for cluster-robust and Driscoll–Kraay covariance estimation.
#[derive(Debug, Clone)]
pub enum ClusterSpec<'a> {
    /// One-way cluster identifiers of length `n`.
    OneWay(&'a [usize]),
    /// Multi-way (2-way or $D$-way) non-nested cluster identifiers, each slice of length `n`.
    MultiWay(Vec<&'a [usize]>),
    /// Driscoll–Kraay panel time identifiers with optional lag truncation.
    DriscollKraay {
        /// Time period identifiers of length `n`.
        time_ids: &'a [usize],
        /// Optional explicit lag truncation bandwidth (`None` selects automatically).
        lags: Option<usize>,
    },
}

/// Unified covariance estimation request passed to [`compute_sandwich_vcov`].
#[derive(Debug, Clone)]
pub struct VcovRequest<'a> {
    /// Covariance estimator kind (`Homoskedastic`, `HC0`–`HC4`, `HAC`, `Clustered`, `DriscollKraay`, `Bootstrap`).
    pub kind: VcovKind,
    /// Optional clustering or panel-time dependence specification.
    pub cluster: Option<ClusterSpec<'a>>,
    /// Optional leverage diagonal $h_{ii}$ (required for `HC2`, `HC3`, `HC4`).
    pub hat_diag: Option<&'a [f64]>,
    /// Optional observation weights (informational / forwarded when needed).
    pub weights: Option<&'a [f64]>,
    /// Residual degrees of freedom (`n - k`), used by `HC1`, `HAC` (when
    /// `small_sample_correction` is enabled), and cluster finite-sample adjustments.
    pub df_resid: f64,
    /// Optional residual variance / dispersion scale $\hat{\sigma}^2$ (used by `Homoskedastic`).
    pub sigma2: Option<f64>,
    /// Project multi-way cluster covariance onto the positive-semidefinite cone (default `true`).
    pub clip_psd: bool,
}

impl<'a> VcovRequest<'a> {
    /// Construct a [`VcovRequest`] for `kind` and residual degrees of freedom `df_resid`.
    #[must_use]
    pub fn new(kind: VcovKind, df_resid: f64) -> Self {
        Self {
            kind,
            cluster: None,
            hat_diag: None,
            weights: None,
            df_resid,
            sigma2: None,
            clip_psd: true,
        }
    }

    /// Attach a [`ClusterSpec`] for one-way/multi-way clustering or Driscoll–Kraay estimation.
    #[must_use]
    pub fn with_cluster(mut self, cluster: ClusterSpec<'a>) -> Self {
        self.cluster = Some(cluster);
        self
    }

    /// Attach leverage diagonal entries $h_{ii}$ for `HC2`/`HC3`/`HC4`.
    #[must_use]
    pub fn with_hat_diag(mut self, hat_diag: &'a [f64]) -> Self {
        self.hat_diag = Some(hat_diag);
        self
    }

    /// Attach observation weights.
    #[must_use]
    pub fn with_weights(mut self, weights: &'a [f64]) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Attach residual variance / dispersion scale $\hat{\sigma}^2$ for homoskedastic scaling.
    #[must_use]
    pub fn with_sigma2(mut self, sigma2: f64) -> Self {
        self.sigma2 = Some(sigma2);
        self
    }

    /// Configure PSD eigenvalue clipping for multi-way cluster covariance.
    #[must_use]
    pub fn with_clip_psd(mut self, clip_psd: bool) -> Self {
        self.clip_psd = clip_psd;
        self
    }
}

/// Scale-equivariant Andrews (1991) AR(1) plug-in automatic bandwidth $b^*$ for Bartlett,
/// Parzen, and QS kernels using exact power-of-two column equilibration so scores across
/// the full binary64 range (`1e-250..1e250`) never underflow `sigma^4` or hit scale floors.
fn andrews_ar1_bandwidth(scores: MatRef<'_, f64>, kernel: HacKernel) -> f64 {
    let n = scores.nrows();
    let p = scores.ncols();
    if n <= 2 || p == 0 {
        return 0.0;
    }

    let mut col_stats: Vec<(f64, f64, i32)> = Vec::with_capacity(p);
    let mut max_sigma_exp = i32::MIN;

    for j in 0..p {
        let mut max_abs = 0.0_f64;
        for t in 0..n {
            max_abs = max_abs.max(scores[(t, j)].abs());
        }
        if max_abs == 0.0 || !max_abs.is_finite() {
            continue;
        }
        let col_exp = pow2_exponent(max_abs);

        let mut s_xy = 0.0_f64;
        let mut s_xx = 0.0_f64;
        for t in 1..n {
            let prev = scale_by_pow2_exp(scores[(t - 1, j)], -col_exp);
            let curr = scale_by_pow2_exp(scores[(t, j)], -col_exp);
            s_xy += prev * curr;
            s_xx += prev * prev;
        }
        if s_xx <= 0.0 || !s_xx.is_finite() || !s_xy.is_finite() {
            continue;
        }
        let rho = (s_xy / s_xx).clamp(-0.97, 0.97);
        let mut rss_norm = 0.0_f64;
        for t in 1..n {
            let prev = scale_by_pow2_exp(scores[(t - 1, j)], -col_exp);
            let curr = scale_by_pow2_exp(scores[(t, j)], -col_exp);
            let err = curr - rho * prev;
            rss_norm += err * err;
        }
        let sigma2_norm = rss_norm / ((n - 1) as f64);
        if sigma2_norm <= 0.0 || !sigma2_norm.is_finite() {
            continue;
        }
        let sig = sigma2_norm.sqrt();
        let sig_e_rel = pow2_exponent(sig);
        let sig_m = scale_by_pow2_exp(sig, -sig_e_rel);
        let total_exp = col_exp + sig_e_rel;
        if total_exp > max_sigma_exp {
            max_sigma_exp = total_exp;
        }
        col_stats.push((rho, sig_m, total_exp));
    }

    if col_stats.is_empty() {
        return 0.0;
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(rho, sig_m, total_exp) in &col_stats {
        let delta_exp = total_exp - max_sigma_exp;
        if delta_exp < -270 {
            continue;
        }
        let sig_rel = scale_by_pow2_exp(sig_m, delta_exp);
        let sigma2 = sig_rel * sig_rel;
        let sigma4 = sigma2 * sigma2;
        let om_rho = 1.0 - rho;
        let op_rho = 1.0 + rho;
        let om_rho4 = om_rho.powi(4);

        den += sigma4 / om_rho4;
        match kernel {
            HacKernel::Bartlett => {
                num += 4.0 * rho * rho * sigma4 / (om_rho.powi(6) * op_rho * op_rho);
            }
            HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                num += 4.0 * rho * rho * sigma4 / om_rho.powi(8);
            }
        }
    }

    if den <= 0.0 || num <= 0.0 || !num.is_finite() || !den.is_finite() {
        return 0.0;
    }

    let alpha = num / den;
    let nf = n as f64;
    let bw = match kernel {
        HacKernel::Bartlett => 1.1447 * (alpha * nf).cbrt(),
        HacKernel::Parzen => 2.6614 * (alpha * nf).powf(0.2),
        HacKernel::QuadraticSpectral => 1.3221 * (alpha * nf).powf(0.2),
    };
    if bw.is_finite() {
        bw.clamp(0.0, (n - 1) as f64)
    } else {
        0.0
    }
}

/// Populate `out = lhs * rhs` via per-entry `dot`, mapping bounded subnormal inner-product
/// underflow (`< 2^-1075`) to `0.0` while preserving non-finite errors (mirroring `safe_gram_xtx`).
fn safe_mat_mul_fallback_into(
    mut out: so_linalg::MatMut<'_, f64>,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
) -> SoResult<()> {
    let m = lhs.nrows();
    let k = lhs.ncols();
    let n = rhs.ncols();
    let rows_lhs: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..k).map(|t| lhs[(i, t)]).collect())
        .collect();
    let cols_rhs: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..k).map(|t| rhs[(t, j)]).collect())
        .collect();
    for i in 0..m {
        for j in 0..n {
            out[(i, j)] = match dot(&rows_lhs[i], &cols_rhs[j]) {
                Ok(v) => v,
                Err(SoError::NumericalInstability(_)) => 0.0,
                Err(err) => return Err(err),
            };
        }
    }
    Ok(())
}

/// Compute HAC meat matrix $M = \Gamma_0 + \sum_{\ell \ge 1} k(\ell/b)(\Gamma_\ell + \Gamma_\ell^\top)$.
fn compute_hac_meat(
    scores: MatRef<'_, f64>,
    kernel: HacKernel,
    lags: Option<usize>,
) -> SoResult<Mat<f64>> {
    let n = scores.nrows();
    let p = scores.ncols();
    let mut meat = safe_gram_xtx(scores)?;

    let (bw, max_lag) = match lags {
        Some(0) => return Ok(meat),
        Some(l) => {
            let l_eff = l.min(n.saturating_sub(1));
            match kernel {
                // Full-series summation 1..=n-1 preserves Bochner PSD & matches R `sandwich::kernHAC`.
                HacKernel::QuadraticSpectral => (l_eff as f64, n.saturating_sub(1)),
                HacKernel::Bartlett | HacKernel::Parzen => ((l_eff + 1) as f64, l_eff),
            }
        }
        None => {
            let b = andrews_ar1_bandwidth(scores, kernel);
            if b <= 0.0 {
                return Ok(meat);
            }
            let max_l = match kernel {
                HacKernel::QuadraticSpectral => n.saturating_sub(1),
                HacKernel::Bartlett | HacKernel::Parzen => (b.floor() as usize).min(n - 1),
            };
            let b_eff = match kernel {
                HacKernel::QuadraticSpectral => b,
                HacKernel::Bartlett | HacKernel::Parzen => (max_l + 1) as f64,
            };
            (b_eff, max_l)
        }
    };

    let mut gamma = Mat::<f64>::zeros(p, p);
    let mut ws = ProductWorkspace::default();
    for lag in 1..=max_lag {
        let w = hac_kernel_weight(kernel, (lag as f64) / bw);
        if w == 0.0 {
            continue;
        }
        let len = n - lag;
        let s_hi = scores.subrows(lag, len).map_err(so_linalg::map_error)?;
        let s_lo = scores.subrows(0, len).map_err(so_linalg::map_error)?;
        match ws.mul_into(0.0, gamma.as_mut(), 1.0, s_hi.transpose(), s_lo) {
            Ok(()) => {}
            Err(SoError::NumericalInstability(_))
                if so_linalg::mat_max_abs(s_hi)? <= 1e100
                    && so_linalg::mat_max_abs(s_lo)? <= 1e100 =>
            {
                safe_mat_mul_fallback_into(gamma.as_mut(), s_hi.transpose(), s_lo)?;
            }
            Err(err) => return Err(err),
        }
        mat_axpy_in_place(w, gamma.as_ref(), meat.as_mut())?;
        mat_axpy_in_place(w, gamma.as_ref().transpose(), meat.as_mut())?;
    }

    symmetrize(&mut meat)?;
    Ok(meat)
}

/// Compute one-way cluster meat $\sum_{g=1}^G S_g S_g^\top$ and return `(meat, n_clusters)`.
fn one_way_cluster_meat(
    scores: MatRef<'_, f64>,
    clusters: &[usize],
) -> SoResult<(Mat<f64>, usize)> {
    let (keys, group_sums) = group_sum_rows(scores, clusters)?;
    let g_count = keys.len();
    if g_count < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cluster-robust covariance requires at least 2 clusters".to_owned(),
            required: 2,
            actual: g_count,
        });
    }
    let meat = safe_gram_xtx(group_sums.as_ref())?;
    Ok((meat, g_count))
}

/// Compute multi-way cluster meat via Cameron–Gelbach–Miller (2011) exact inclusion-exclusion.
fn multi_way_cluster_meat(
    scores: MatRef<'_, f64>,
    ways: &[&[usize]],
    df_resid: f64,
    small_sample_correction: bool,
) -> SoResult<Mat<f64>> {
    let n = scores.nrows();
    let p = scores.ncols();
    let d = ways.len();
    if d == 0 {
        return Err(SoError::InvalidInput(
            "MultiWay cluster specification must contain at least one clustering dimension"
                .to_owned(),
        ));
    }
    if d > 10 {
        return Err(SoError::InvalidInput(format!(
            "MultiWay clustering supports at most 10 dimensions, got {d}"
        )));
    }
    for (dim_idx, way) in ways.iter().enumerate() {
        if way.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("MultiWay cluster dimension {dim_idx}"),
                expected: n,
                actual: way.len(),
            });
        }
    }

    let n_subsets = (1usize << d) - 1;
    let mut total_meat = Mat::<f64>::zeros(p, p);

    for mask in 1..=n_subsets {
        let k_bits = mask.count_ones() as usize;
        let sign = if (k_bits - 1).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };

        let mut key_to_code: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        let mut codes = Vec::with_capacity(n);
        for i in 0..n {
            let mut key = Vec::with_capacity(k_bits);
            for (bit, way) in ways.iter().enumerate() {
                if (mask & (1usize << bit)) != 0 {
                    key.push(way[i]);
                }
            }
            let next_id = key_to_code.len();
            let code = *key_to_code.entry(key).or_insert(next_id);
            codes.push(code);
        }

        let g_count = key_to_code.len();
        if g_count < 2 {
            return Err(SoError::InsufficientObservations {
                context: "multi-way cluster intersection requires at least 2 clusters".to_owned(),
                required: 2,
                actual: g_count,
            });
        }

        let ssc = if small_sample_correction {
            if !df_resid.is_finite() || df_resid <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "small-sample cluster adjustment requires positive df_resid, got {df_resid}"
                )));
            }
            let gf = g_count as f64;
            let nf = n as f64;
            (gf / (gf - 1.0)) * ((nf - 1.0) / df_resid)
        } else {
            1.0
        };

        let factor = sign * ssc;
        let group_sums = group_sum_rows_coded(scores, &codes, g_count)?;
        let sub_meat = safe_gram_xtx(group_sums.as_ref())?;
        mat_axpy_in_place(factor, sub_meat.as_ref(), total_meat.as_mut())?;
    }

    symmetrize(&mut total_meat)?;
    Ok(total_meat)
}

/// Sandwich contraction $B M B^\top$ with explicit symmetrization.
fn sandwich_contract(bread: MatRef<'_, f64>, meat: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let bm = match mat_mul(bread, meat) {
        Ok(m) => m,
        Err(SoError::NumericalInstability(_))
            if so_linalg::mat_max_abs(bread)? <= 1e100
                && so_linalg::mat_max_abs(meat)? <= 1e100 =>
        {
            let mut m = Mat::<f64>::zeros(bread.nrows(), meat.ncols());
            safe_mat_mul_fallback_into(m.as_mut(), bread, meat)?;
            m
        }
        Err(err) => return Err(err),
    };
    let mut vcov = match mat_mul_t(bm.as_ref(), bread) {
        Ok(m) => m,
        Err(SoError::NumericalInstability(_))
            if so_linalg::mat_max_abs(bm.as_ref())? <= 1e100
                && so_linalg::mat_max_abs(bread)? <= 1e100 =>
        {
            let mut m = Mat::<f64>::zeros(bm.nrows(), bread.nrows());
            safe_mat_mul_fallback_into(m.as_mut(), bm.as_ref(), bread.transpose())?;
            m
        }
        Err(err) => return Err(err),
    };
    symmetrize(&mut vcov)?;
    Ok(vcov)
}

/// Construct HC2/HC3/HC4 scores without requiring a second score matrix for OLS.
pub(crate) fn leverage_adjusted_scores(
    n: usize,
    p: usize,
    req: &VcovRequest<'_>,
    score: impl Fn(usize, usize) -> f64,
) -> SoResult<Mat<f64>> {
    let hat = req.hat_diag.ok_or_else(|| {
        SoError::InvalidInput(format!(
            "{} requires leverage diagonal `hat_diag` in VcovRequest",
            req.kind
        ))
    })?;
    if hat.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "VcovRequest::hat_diag".to_owned(),
            expected: n,
            actual: hat.len(),
        });
    }
    validate_finite_slice("hat_diag", hat)?;
    let p_eff: f64 = hat.iter().sum::<f64>().max(1.0);
    let nf = n as f64;

    let mut multipliers = Vec::with_capacity(n);
    for (i, &hi) in hat.iter().enumerate() {
        let om_h = 1.0 - hi;
        if om_h <= 1e-12 {
            return Err(SoError::NumericalInstability(format!(
                "{}: observation {i} has leverage h_ii = {hi:.6} >= 1; variance adjustment is undefined",
                req.kind
            )));
        }
        let mult = match req.kind {
            VcovKind::HC2 => om_h.powf(-0.5),
            VcovKind::HC3 => 1.0 / om_h,
            VcovKind::HC4 => {
                let delta = (nf * hi / p_eff).min(4.0);
                om_h.powf(-0.5 * delta)
            }
            _ => 1.0,
        };
        multipliers.push(mult);
    }
    // Compute each leverage adjustment once, then stream the score columns.
    Ok(Mat::from_fn(n, p, |i, j| multipliers[i] * score(i, j)))
}

/// Generalized sandwich covariance estimator $V = B M B^\top$ shared across OLS, WLS, GLM,
/// GEE, Discrete MLE, RLM, and downstream econometric estimators.
///
/// # Conventions
///
/// - `bread` ($B \in \mathbb{R}^{p \times p}$) is the inverse information / inverse Gram
///   matrix (e.g., $(X^\top X)^{-1}$ for OLS, $(X^\top W X)^{-1}$ for WLS/GLM, or $H^{-1}$ for MLE).
/// - `scores` ($S \in \mathbb{R}^{n \times p}$) stores observation-level score vectors $s_i^\top$
///   in row $i$ (e.g., $x_i e_i$ for OLS, $w_i x_i e_i$ for WLS, $\nabla_\theta \ell_i$ for MLE).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`],
/// [`SoError::InsufficientObservations`], or [`SoError::NumericalInstability`] if dimensions,
/// leverages, degrees of freedom, or cluster specifications are invalid.
pub fn compute_sandwich_vcov(
    bread: MatRef<'_, f64>,
    scores: MatRef<'_, f64>,
    req: &VcovRequest<'_>,
) -> SoResult<Mat<f64>> {
    let p = bread.nrows();
    if p == 0 || bread.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "compute_sandwich_vcov bread (must be square non-empty)".to_owned(),
            expected: p,
            actual: bread.ncols(),
        });
    }
    let n = scores.nrows();
    if n == 0 || scores.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "compute_sandwich_vcov scores columns".to_owned(),
            expected: p,
            actual: scores.ncols(),
        });
    }
    validate_finite_mat("bread", bread)?;
    validate_finite_mat("scores", scores)?;

    if let Some(w) = req.weights {
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "compute_sandwich_vcov weights".to_owned(),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
    }

    match req.kind {
        VcovKind::Homoskedastic => {
            let scale = req.sigma2.unwrap_or(1.0);
            if !scale.is_finite() || scale < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Homoskedastic sigma2 must be finite and non-negative, got {scale}"
                )));
            }
            let mut out = Mat::from_fn(p, p, |i, j| scale * bread[(i, j)]);
            symmetrize(&mut out)?;
            Ok(out)
        }
        VcovKind::HC0 => {
            let meat = safe_gram_xtx(scores)?;
            sandwich_contract(bread, meat.as_ref())
        }
        VcovKind::HC1 => {
            if !req.df_resid.is_finite() || req.df_resid <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "HC1 requires positive df_resid, got {}",
                    req.df_resid
                )));
            }
            let factor = (n as f64) / req.df_resid;
            let meat = safe_gram_xtx(scores)?;
            let mut vcov = sandwich_contract(bread, meat.as_ref())?;
            mat_scal_in_place(factor, vcov.as_mut())?;
            Ok(vcov)
        }
        VcovKind::HC2 | VcovKind::HC3 | VcovKind::HC4 => {
            let scaled = leverage_adjusted_scores(n, p, req, |i, j| scores[(i, j)])?;
            let meat = safe_gram_xtx(scaled.as_ref())?;
            sandwich_contract(bread, meat.as_ref())
        }
        VcovKind::HAC {
            kernel,
            lags,
            small_sample_correction,
        } => {
            let factor = if small_sample_correction {
                if !req.df_resid.is_finite() || req.df_resid <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "HAC small-sample correction requires positive df_resid, got {}",
                        req.df_resid
                    )));
                }
                Some((n as f64) / req.df_resid)
            } else {
                None
            };
            let meat = compute_hac_meat(scores, kernel, lags)?;
            let mut vcov = sandwich_contract(bread, meat.as_ref())?;
            if let Some(f) = factor {
                mat_scal_in_place(f, vcov.as_mut())?;
            }
            Ok(vcov)
        }
        VcovKind::Clustered {
            small_sample_correction,
            ..
        } => {
            let spec = req.cluster.as_ref().ok_or_else(|| {
                SoError::InvalidInput(
                    "Clustered covariance requires `ClusterSpec::OneWay` or `ClusterSpec::MultiWay`"
                        .to_owned(),
                )
            })?;
            match spec {
                ClusterSpec::OneWay(clusters) => {
                    let (mut meat, g_count) = one_way_cluster_meat(scores, clusters)?;
                    if small_sample_correction {
                        if !req.df_resid.is_finite() || req.df_resid <= 0.0 {
                            return Err(SoError::InvalidInput(format!(
                                "Clustered SSC requires positive df_resid, got {}",
                                req.df_resid
                            )));
                        }
                        let gf = g_count as f64;
                        let nf = n as f64;
                        let factor = (gf / (gf - 1.0)) * ((nf - 1.0) / req.df_resid);
                        mat_scal_in_place(factor, meat.as_mut())?;
                    }
                    sandwich_contract(bread, meat.as_ref())
                }
                ClusterSpec::MultiWay(ways) => {
                    let meat = multi_way_cluster_meat(
                        scores,
                        ways,
                        req.df_resid,
                        small_sample_correction,
                    )?;
                    let vcov = sandwich_contract(bread, meat.as_ref())?;
                    if req.clip_psd && ways.len() >= 2 {
                        let eig = SymEigSolver::factor(vcov.as_ref())?;
                        eig.nearest_psd(0.0)
                    } else {
                        Ok(vcov)
                    }
                }
                ClusterSpec::DriscollKraay { .. } => Err(SoError::InvalidInput(
                    "VcovKind::Clustered requires ClusterSpec::OneWay or MultiWay, not DriscollKraay"
                        .to_owned(),
                )),
            }
        }
        VcovKind::DriscollKraay { lags } => {
            let spec = req.cluster.as_ref().ok_or_else(|| {
                SoError::InvalidInput(
                    "DriscollKraay covariance requires `ClusterSpec::DriscollKraay`".to_owned(),
                )
            })?;
            let (time_ids, eff_lags) = match spec {
                ClusterSpec::DriscollKraay {
                    time_ids,
                    lags: spec_lags,
                } => (*time_ids, lags.or(*spec_lags)),
                _ => {
                    return Err(SoError::InvalidInput(
                        "VcovKind::DriscollKraay requires ClusterSpec::DriscollKraay".to_owned(),
                    ));
                }
            };
            if time_ids.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "DriscollKraay time_ids".to_owned(),
                    expected: n,
                    actual: time_ids.len(),
                });
            }
            let (keys, time_scores) = group_sum_rows(scores, time_ids)?;
            let t_count = keys.len();
            if t_count < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Driscoll-Kraay covariance requires at least 2 time periods"
                        .to_owned(),
                    required: 2,
                    actual: t_count,
                });
            }
            let meat = compute_hac_meat(time_scores.as_ref(), HacKernel::Bartlett, eff_lags)?;
            sandwich_contract(bread, meat.as_ref())
        }
        VcovKind::Bootstrap { n_boot, seed } => {
            if n_boot < 2 {
                return Err(SoError::InvalidInput(format!(
                    "Bootstrap covariance requires n_boot >= 2, got {n_boot}"
                )));
            }
            let streams = SoRng::seed(seed).split_streams(n_boot);
            let boot_vecs: Vec<Vec<f64>> = streams
                .into_par_iter()
                .map(|mut rng| {
                    let mut w_boot = Vec::with_capacity(n);
                    for _ in 0..n {
                        w_boot.push(if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 });
                    }
                    let mut s_sum = vec![0.0_f64; p];
                    mat_vec_mul_into(scores.transpose(), &w_boot, &mut s_sum)?;
                    mat_vec_mul(bread, &s_sum)
                })
                .collect::<SoResult<_>>()?;

            let mut mean = vec![0.0_f64; p];
            for v in &boot_vecs {
                axpy(1.0, v, &mut mean)?;
            }
            so_linalg::scal(1.0 / (n_boot as f64), &mut mean);

            let centered = Mat::from_fn(n_boot, p, |b, j| boot_vecs[b][j] - mean[j]);
            let mut vcov = safe_gram_xtx(centered.as_ref())?;
            mat_scal_in_place(1.0 / ((n_boot - 1) as f64), vcov.as_mut())?;
            Ok(vcov)
        }
    }
}

/// Compute a sandwich covariance matrix directly from a linear design matrix `x`,
/// residuals `resid`, optional non-negative observation `weights`, and covariance
/// specification (`kind`, optional `cluster`, `clip_psd`).
///
/// Internally computes the column-equilibrated weighted design QR factorization,
/// bread $(X^\top W X)^+$, leverage diagonal, residual degrees of freedom, weighted
/// score matrix $W X e$, and weighted residual variance before delegating to
/// [`compute_sandwich_vcov`].
///
/// # Errors
///
/// Returns [`SoError`] if `x`, `resid`, or `weights` are empty, mismatched, or non-finite,
/// if any weight is negative, or if the requested covariance estimator fails validation.
pub fn compute_linear_sandwich_vcov(
    x: MatRef<'_, f64>,
    resid: &[f64],
    weights: Option<&[f64]>,
    kind: VcovKind,
    cluster: Option<ClusterSpec<'_>>,
    clip_psd: bool,
) -> SoResult<Mat<f64>> {
    let (n, p) = validate_xy("compute_linear_sandwich_vcov", x, resid)?;
    if let Some(w) = weights {
        if w.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "compute_linear_sandwich_vcov weights length".to_owned(),
                expected: n,
                actual: w.len(),
            });
        }
        validate_finite_slice("weights", w)?;
        for (idx, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "compute_linear_sandwich_vcov weight at index {idx} must be non-negative, got {wi}"
                )));
            }
        }
    }

    let x_eff_storage = weights.map(|w| Mat::from_fn(n, p, |i, j| w[i].sqrt() * x[(i, j)]));
    let x_eff = x_eff_storage.as_ref().map_or(x, Mat::as_ref);
    let qr = ColPivQrSolver::factor_equilibrated(x_eff)?;
    let bread = qr.xtx_pinv()?;
    let hat_diag = qr.hat_diag()?;
    let df_resid = ((n as f64) - (qr.rank() as f64)).max(0.0);
    let scores = Mat::from_fn(n, p, |i, j| {
        let wi = weights.map_or(1.0, |w| w[i]);
        wi * x[(i, j)] * resid[i]
    });

    let mut req = VcovRequest::new(kind, df_resid)
        .with_hat_diag(&hat_diag)
        .with_clip_psd(clip_psd);
    if let Some(w) = weights {
        req = req.with_weights(w);
    }
    if df_resid > 0.0 {
        let r_norm = match weights {
            Some(w) => weighted_l2_norm(resid, w)?,
            None => l2_norm(resid),
        };
        let s = r_norm / df_resid.sqrt();
        req = req.with_sigma2(s * s);
    }
    if let Some(spec) = cluster {
        req = req.with_cluster(spec);
    }
    compute_sandwich_vcov(bread.as_ref(), scores.as_ref(), &req)
}

/// Bell–McCaffrey (2002) / Pustejovsky–Tipton (2018) leverage-adjusted cluster-robust (`CR2`)
/// covariance estimate with exact per-coefficient Satterthwaite degrees of freedom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cr2Result {
    /// CR2 cluster-robust covariance matrix ($p \times p$).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// CR2 standard errors $\sqrt{\operatorname{diag}(\text{vcov})}$.
    pub std_errors: Vec<f64>,
    /// Exact Bell–McCaffrey Satterthwaite degrees of freedom for each coefficient.
    pub satterthwaite_df: Vec<f64>,
    /// Number of clusters $G$.
    pub n_clusters: usize,
}

/// Compute Bell–McCaffrey (2002) leverage-adjusted cluster-robust covariance (`CR2`)
/// together with exact Satterthwaite degrees of freedom for every coefficient.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are non-finite, dimensions mismatch, weights are negative,
/// fewer than 2 clusters are present, or eigendecomposition fails.
pub fn compute_cr2_vcov(
    x: MatRef<'_, f64>,
    resid: &[f64],
    clusters: &[usize],
    weights: Option<&[f64]>,
) -> SoResult<Cr2Result> {
    let (n, p) = validate_xy("compute_cr2_vcov", x, resid)?;
    if clusters.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "compute_cr2_vcov clusters".to_owned(),
            expected: n,
            actual: clusters.len(),
        });
    }
    let sqrt_w: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "compute_cr2_vcov weights".to_owned(),
                    expected: n,
                    actual: w.len(),
                });
            }
            validate_finite_slice("weights", w)?;
            let mut out = Vec::with_capacity(n);
            for (i, &wi) in w.iter().enumerate() {
                if wi < 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "compute_cr2_vcov: negative weight {wi} at index {i}"
                    )));
                }
                out.push(wi.sqrt());
            }
            out
        }
        None => vec![1.0_f64; n],
    };

    // Exclude zero-weight observations and dead all-zero-weight clusters before forming
    // whitened design, H_gg, A_g, meat, and Bell-McCaffrey Satterthwaite degrees of freedom.
    let active: Vec<usize> = (0..n).filter(|&i| sqrt_w[i] > 0.0).collect();
    let n_act = active.len();
    if n_act == 0 {
        return Err(SoError::InsufficientObservations {
            context: "CR2 covariance active observations".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Whitened design X_tilde = W^{1/2} X and residuals e_tilde = W^{1/2} e, equilibrated by
    // exact powers of two so H_gg, A_g, bread, meat, and Satterthwaite df are scale-invariant.
    let x_tilde = Mat::from_fn(n_act, p, |r, j| sqrt_w[active[r]] * x[(active[r], j)]);
    let (qr, scales, is_zero, x_eq) = factor_equilibrated_qr_mat(x_tilde.as_ref(), n_act)?;
    let bread_eq = qr.xtx_pinv()?;

    // Group active local row indices deterministically by cluster id.
    let mut group_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (r, &orig_i) in active.iter().enumerate() {
        group_rows.entry(clusters[orig_i]).or_default().push(r);
    }
    let n_clusters = group_rows.len();
    if n_clusters < 2 {
        return Err(SoError::InsufficientObservations {
            context: "CR2 covariance requires at least 2 clusters".to_owned(),
            required: 2,
            actual: n_clusters,
        });
    }

    let mut meat_eq = Mat::<f64>::zeros(p, p);
    // Store per-cluster A_g and X_eq_g for exact O(G^2 p) Satterthwaite df calculation.
    let mut cluster_a_x: Vec<(Mat<f64>, Mat<f64>)> = Vec::with_capacity(n_clusters);

    for rows in group_rows.values() {
        let ng = rows.len();
        let xg = Mat::from_fn(ng, p, |r, j| x_eq[(rows[r], j)]);
        let eg: Vec<f64> = rows
            .iter()
            .map(|&local_r| {
                let orig_i = active[local_r];
                sqrt_w[orig_i] * resid[orig_i]
            })
            .collect();

        // H_gg = X_g_eq B_eq X_g_eq^T, I - H_gg symmetric PSD (exact invariant to column scaling).
        let xgb = mat_mul(xg.as_ref(), bread_eq.as_ref())?;
        let h_gg = mat_mul_t(xgb.as_ref(), xg.as_ref())?;
        let mut imh = Mat::from_fn(ng, ng, |r, c| {
            let eye = if r == c { 1.0 } else { 0.0 };
            eye - h_gg[(r, c)]
        });
        symmetrize(&mut imh)?;

        // Symmetric generalized inverse square root A_g = (I - H_gg)^{+1/2} with absolute 1e-10 cutoff.
        let eig = SymEigSolver::factor(imh.as_ref())?;
        let lam_max = eig.eigenvalues().last().copied().unwrap_or(0.0);
        let a_g = if lam_max <= 1e-10 {
            Mat::<f64>::zeros(ng, ng)
        } else {
            eig.inv_sqrt_psd(1e-10 / lam_max)?
        };

        // Adjusted cluster score: s_g_eq = X_g_eq^T A_g e_g.
        let a_eg = mat_vec_mul(a_g.as_ref(), &eg)?;
        let s_g = mat_vec_mul(xg.as_ref().transpose(), &a_eg)?;
        syr_into(1.0, meat_eq.as_mut(), 1.0, &s_g)?;

        let a_xg = mat_mul(a_g.as_ref(), xg.as_ref())?;
        cluster_a_x.push((a_xg, xg));
    }

    let vcov_eq = sandwich_contract(bread_eq.as_ref(), meat_eq.as_ref())?;
    let mut vcov = Mat::from_fn(p, p, |i, j| {
        if is_zero[i] || is_zero[j] {
            0.0
        } else {
            vcov_eq[(i, j)] / (scales[i] * scales[j])
        }
    });
    symmetrize(&mut vcov)?;
    let std_errors = std_errors_from_vcov(vcov.as_ref());

    // Exact Bell-McCaffrey Satterthwaite degrees of freedom for each coordinate contrast e_j
    // (homogeneous of degree 0 in c, so identical in equilibrated coordinates).
    let mut satterthwaite_df = Vec::with_capacity(p);
    for j in 0..p {
        let mut b_ej = vec![0.0_f64; p];
        for (i, slot) in b_ej.iter_mut().enumerate() {
            *slot = bread_eq[(i, j)];
        }
        let df_j = satterthwaite_df_for_b_contrast(&cluster_a_x, bread_eq.as_ref(), &b_ej)?;
        satterthwaite_df.push(df_j);
    }

    Ok(Cr2Result {
        vcov,
        std_errors,
        satterthwaite_df,
        n_clusters,
    })
}

#[inline]
fn dot_underflow_zero(a: &[f64], b: &[f64]) -> SoResult<f64> {
    match dot(a, b) {
        Ok(v) => Ok(v),
        Err(SoError::NumericalInstability(_)) if inf_norm(a) <= 1e100 && inf_norm(b) <= 1e100 => {
            Ok(0.0)
        }
        Err(err) => Err(err),
    }
}

/// Exact Bell–McCaffrey Satterthwaite df $\nu = (\operatorname{tr} P)^2 / \operatorname{tr}(P^2)$
/// where $P_{gh} = \delta_{gh} \|q_g\|_2^2 - r_g^\top B r_h$, $q_g = A_g \tilde{X}_g (B c)$,
/// and $r_g = \tilde{X}_g^\top q_g$.
fn satterthwaite_df_for_b_contrast(
    cluster_a_x: &[(Mat<f64>, Mat<f64>)],
    bread: MatRef<'_, f64>,
    b_c: &[f64],
) -> SoResult<f64> {
    let g_count = cluster_a_x.len();
    let mut q_norm2 = Vec::with_capacity(g_count);
    let mut r_vecs = Vec::with_capacity(g_count);
    let mut br_vecs = Vec::with_capacity(g_count);

    for (a_xg, xg) in cluster_a_x {
        let qg = mat_vec_mul(a_xg.as_ref(), b_c)?;
        let qg_norm = l2_norm(&qg);
        let n2 = qg_norm * qg_norm;
        let rg = mat_vec_mul(xg.as_ref().transpose(), &qg)?;
        let brg = mat_vec_mul(bread, &rg)?;
        q_norm2.push(n2);
        r_vecs.push(rg);
        br_vecs.push(brg);
    }

    let mut tr_p = 0.0_f64;
    let mut tr_p2 = 0.0_f64;
    for g in 0..g_count {
        let r_b_r_gg = dot_underflow_zero(&r_vecs[g], &br_vecs[g])?;
        let p_gg = q_norm2[g] - r_b_r_gg;
        tr_p += p_gg;
        tr_p2 += p_gg * p_gg;

        for br_h in br_vecs.iter().take(g_count).skip(g + 1) {
            let r_b_r_gh = dot_underflow_zero(&r_vecs[g], br_h)?;
            let p_gh = -r_b_r_gh;
            tr_p2 += 2.0 * p_gh * p_gh;
        }
    }

    Ok(if tr_p2 > 0.0 && tr_p.is_finite() && tr_p2.is_finite() {
        (tr_p * tr_p) / tr_p2
    } else {
        (g_count.saturating_sub(1)) as f64
    })
}

/// Multiplier weight distribution for wild cluster bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WildBootstrapWeight {
    /// Rademacher two-point distribution $\{-1, +1\}$ with probability $1/2$ each.
    #[default]
    Rademacher,
    /// Webb (2023) 6-point distribution $\{-\sqrt{3/2}, -1, -\sqrt{1/2}, \sqrt{1/2}, 1, \sqrt{3/2}\}$
    /// recommended when the number of clusters $G < 12$.
    Webb6,
}

impl WildBootstrapWeight {
    #[inline]
    fn sample(self, rng: &mut SoRng) -> f64 {
        match self {
            Self::Rademacher => {
                if rng.next_u64() & 1 == 0 {
                    1.0
                } else {
                    -1.0
                }
            }
            Self::Webb6 => {
                const WEBB_POINTS: [f64; 6] = [
                    -1.224_744_871_391_589,
                    -1.0,
                    -FRAC_1_SQRT_2,
                    FRAC_1_SQRT_2,
                    1.0,
                    1.224_744_871_391_589,
                ];
                WEBB_POINTS[(rng.next_u64() % 6) as usize]
            }
        }
    }
}

/// Configuration for [`wild_cluster_bootstrap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WildBootstrapConfig {
    /// Number of bootstrap replications $B$ (default `999`).
    pub n_boot: usize,
    /// Multiplier weight distribution (default [`WildBootstrapWeight::Rademacher`]).
    pub weight: WildBootstrapWeight,
    /// Deterministic 64-bit RNG seed (default `42`).
    pub seed: u64,
    /// Apply small-sample cluster correction $\frac{G}{G-1} \frac{n-1}{n-p}$ (default `true`).
    pub small_sample_correction: bool,
}

impl Default for WildBootstrapConfig {
    fn default() -> Self {
        Self {
            n_boot: 999,
            weight: WildBootstrapWeight::Rademacher,
            seed: 42,
            small_sample_correction: true,
        }
    }
}

/// Result of a Restricted Wild Cluster Bootstrap (WCR) hypothesis test for $H_0: c^\top \beta = q$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WildBootstrapResult {
    /// Point estimate $c^\top \hat{\beta}$.
    pub estimate: f64,
    /// Null hypothesized value $q$.
    pub null_value: f64,
    /// Observed cluster-robust $t$-statistic $(c^\top \hat{\beta} - q) / \widehat{\operatorname{SE}}_{\text{CL}}$.
    pub t_observed: f64,
    /// Symmetric two-sided wild cluster bootstrap p-value.
    pub p_value: f64,
    /// Bootstrap distribution of studentized $t^{*(b)}$ statistics (length `n_boot`).
    pub boot_t_stats: Vec<f64>,
    /// Number of bootstrap replications $B$.
    pub n_boot: usize,
    /// Number of distinct clusters $G$.
    pub n_clusters: usize,
}

/// Fast Rayon-parallel deterministic Restricted Wild Cluster Bootstrap (WCR;
/// Cameron–Gelbach–Miller 2008; Roodman–Nielsen–MacKinnon–Webb 2019) for testing the
/// linear hypothesis $H_0: c^\top \beta = q$.
///
/// Uses exact cluster score and Gram sufficient statistics ($O(G p)$ per bootstrap draw)
/// and pure [`SoRng::split_streams`] stream derivation for bit-reproducible parallel results.
///
/// # Errors
///
/// Returns [`SoError`] if inputs are invalid, `n_boot < 1`, fewer than 2 clusters exist,
/// `contrast` is degenerate ($c^\top (X^\top X)^+ c \le 0$), or `df_resid <= 0`.
pub fn wild_cluster_bootstrap(
    x: MatRef<'_, f64>,
    y: &[f64],
    clusters: &[usize],
    contrast: &[f64],
    null_value: f64,
    config: &WildBootstrapConfig,
) -> SoResult<WildBootstrapResult> {
    let (n, p) = validate_xy("wild_cluster_bootstrap", x, y)?;
    if clusters.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "wild_cluster_bootstrap clusters".to_owned(),
            expected: n,
            actual: clusters.len(),
        });
    }
    if contrast.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "wild_cluster_bootstrap contrast".to_owned(),
            expected: p,
            actual: contrast.len(),
        });
    }
    validate_finite_slice("contrast", contrast)?;
    if !null_value.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "null_value".to_owned(),
            index: 0,
        });
    }
    if config.n_boot == 0 {
        return Err(SoError::InvalidInput(
            "WildBootstrapConfig::n_boot must be at least 1".to_owned(),
        ));
    }
    validate_non_empty("y", y)?;

    let (qr, scales, is_zero, x_eq) = factor_equilibrated_qr_mat(x, n)?;
    let rank = qr.rank();
    let df_resid = (n as f64) - (rank as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "wild_cluster_bootstrap".to_owned(),
            required: rank + 1,
            actual: n,
        });
    }

    // Map contrast into equilibrated coordinates: X beta = X_eq beta_eq => c^T beta = c_eq^T beta_eq
    // where c_eq[j] = contrast[j] / scales[j], then normalize c_eq by power-of-two c_scale so all
    // intermediate quantities remain O(1).
    let mut c_eq = Vec::with_capacity(p);
    for j in 0..p {
        if is_zero[j] && contrast[j] != 0.0 {
            return Err(SoError::SingularMatrix(
                "wild_cluster_bootstrap: contrast loads on a zero design column".to_owned(),
            ));
        }
        c_eq.push(if is_zero[j] {
            0.0
        } else {
            contrast[j] / scales[j]
        });
    }
    let max_c = inf_norm(&c_eq);
    if max_c == 0.0 || !max_c.is_finite() {
        return Err(SoError::SingularMatrix(
            "wild_cluster_bootstrap: contrast lies in null space of design matrix".to_owned(),
        ));
    }
    let c_scale = so_linalg::exact_pow2_scale(max_c);
    let c_unit: Vec<f64> = c_eq.iter().map(|&v| v / c_scale).collect();
    let null_unit = null_value / c_scale;

    let beta_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(y))?.as_ref());
    let bread_eq = qr.xtx_pinv()?;

    let u_unit = mat_vec_mul(bread_eq.as_ref(), &c_unit)?;
    let c_b_c_unit = dot(&c_unit, &u_unit)?;
    let c_unit_norm = l2_norm(&c_unit);
    let c_unit_norm2 = c_unit_norm * c_unit_norm;
    let rel_floor = ((n.max(p) as f64) * f64::EPSILON).powi(2) * c_unit_norm2;
    if !c_b_c_unit.is_finite() || c_b_c_unit <= rel_floor {
        return Err(SoError::SingularMatrix(
            "wild_cluster_bootstrap: contrast lies in null space of design matrix".to_owned(),
        ));
    }
    if rank < p {
        // Verify estimability in equilibrated coordinates: ||(I - X_eq^+ X_eq) c_unit|| <= 1e-10 ||c_unit||.
        let x_u = mat_vec_mul(x_eq.as_ref(), &u_unit)?;
        let proj_c = mat_vec_mul(x_eq.as_ref().transpose(), &x_u)?;
        let orth: Vec<f64> = c_unit
            .iter()
            .zip(proj_c.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        if l2_norm(&orth) > 1e-10 * c_unit_norm {
            return Err(SoError::SingularMatrix(
                "wild_cluster_bootstrap: contrast is not estimable in rank-deficient design"
                    .to_owned(),
            ));
        }
    }

    let estimate_unit = dot(&c_unit, &beta_eq)?;
    let estimate = estimate_unit * c_scale;
    let gap_unit = estimate_unit - null_unit;

    // Observed unrestricted cluster-robust t-statistic in equilibrated coordinates.
    let fitted_u = mat_vec_mul(x_eq.as_ref(), &beta_eq)?;
    let scores_u = Mat::from_fn(n, p, |i, j| x_eq[(i, j)] * (y[i] - fitted_u[i]));
    let req_cl = VcovRequest::new(
        VcovKind::Clustered {
            groups: 0,
            small_sample_correction: config.small_sample_correction,
        },
        df_resid,
    )
    .with_cluster(ClusterSpec::OneWay(clusters));
    let vcov_obs_eq = compute_sandwich_vcov(bread_eq.as_ref(), scores_u.as_ref(), &req_cl)?;
    let var_obs_unit = so_linalg::quad_form(&c_unit, vcov_obs_eq.as_ref())?;
    if !var_obs_unit.is_finite() || var_obs_unit <= 0.0 {
        return Err(SoError::NumericalInstability(
            "wild_cluster_bootstrap: observed cluster-robust variance is non-positive".to_owned(),
        ));
    }
    let t_observed = gap_unit / var_obs_unit.sqrt();

    // Restricted OLS imposing c_unit^T beta_tilde_eq = null_unit.
    let scale_r = gap_unit / c_b_c_unit;
    let beta_tilde_eq: Vec<f64> = beta_eq
        .iter()
        .zip(u_unit.iter())
        .map(|(&bh, &ui)| bh - scale_r * ui)
        .collect();
    let fitted_r = mat_vec_mul(x_eq.as_ref(), &beta_tilde_eq)?;
    let resid_r: Vec<f64> = y
        .iter()
        .zip(fitted_r.iter())
        .map(|(&yi, &fi)| yi - fi)
        .collect();

    // Precompute cluster sufficient statistics (d_g, a_g = u^T d_g, f_g = M_g u) in equilibrated units.
    let mut group_rows: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &cid) in clusters.iter().enumerate() {
        group_rows.entry(cid).or_default().push(i);
    }
    let n_clusters = group_rows.len();
    if n_clusters < 2 {
        return Err(SoError::InsufficientObservations {
            context: "wild_cluster_bootstrap requires at least 2 clusters".to_owned(),
            required: 2,
            actual: n_clusters,
        });
    }

    let ssc = if config.small_sample_correction {
        let gf = n_clusters as f64;
        let nf = n as f64;
        (gf / (gf - 1.0)) * ((nf - 1.0) / df_resid)
    } else {
        1.0
    };

    let mut d_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_clusters);
    let mut a_scalars: Vec<f64> = Vec::with_capacity(n_clusters);
    let mut f_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_clusters);

    for rows in group_rows.values() {
        let ng = rows.len();
        let xg = Mat::from_fn(ng, p, |r, j| x_eq[(rows[r], j)]);
        let eg: Vec<f64> = rows.iter().map(|&idx| resid_r[idx]).collect();
        let dg = mat_vec_mul(xg.as_ref().transpose(), &eg)?;
        let ag = dot(&u_unit, &dg)?;
        let xgu = mat_vec_mul(xg.as_ref(), &u_unit)?;
        let fg = mat_vec_mul(xg.as_ref().transpose(), &xgu)?;
        d_vecs.push(dg);
        a_scalars.push(ag);
        f_vecs.push(fg);
    }

    // Parallel deterministic bootstrap using independent split streams.
    let weight_dist = config.weight;
    let var_star_floor = 1e-30 * var_obs_unit;
    let streams = SoRng::seed(config.seed).split_streams(config.n_boot);
    let boot_t_stats: Vec<f64> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut v_weights = Vec::with_capacity(n_clusters);
            let mut s_star = vec![0.0_f64; p];
            for dg in &d_vecs {
                let vg = weight_dist.sample(&mut rng);
                v_weights.push(vg);
                axpy(vg, dg, &mut s_star)?;
            }
            let delta = mat_vec_mul(bread_eq.as_ref(), &s_star)?;
            let num = dot(&c_unit, &delta)?;

            let mut sum_sq = 0.0_f64;
            for ((&vg, &ag), fg) in v_weights.iter().zip(a_scalars.iter()).zip(f_vecs.iter()) {
                let fg_delta = dot(fg, &delta)?;
                let u_sg = vg * ag - fg_delta;
                sum_sq += u_sg * u_sg;
            }
            let var_star = ssc * sum_sq;
            Ok(if var_star > var_star_floor && var_star.is_finite() {
                num / var_star.sqrt()
            } else {
                0.0
            })
        })
        .collect::<SoResult<_>>()?;

    let abs_obs = t_observed.abs();
    let exceed = boot_t_stats
        .iter()
        .filter(|&&tb| tb.abs() >= abs_obs)
        .count();
    let p_value = ((exceed + 1) as f64) / ((config.n_boot + 1) as f64);

    Ok(WildBootstrapResult {
        estimate,
        null_value,
        t_observed,
        p_value,
        boot_t_stats,
        n_boot: config.n_boot,
        n_clusters,
    })
}

#[cfg(test)]
mod hac_regression_tests {
    use super::*;

    #[test]
    fn bug_hac1_quadratic_spectral_fixed_lags_sums_full_series_and_stays_psd() {
        let n = 60usize;
        let mut rng = SoRng::seed(202_604);
        let mut s = Mat::<f64>::zeros(n, 2);
        let mut a = 0.0_f64;
        let mut b = 0.0_f64;
        for t in 0..n {
            a = 0.7 * a + rng.standard_normal();
            b = -0.6 * b + 0.4 * a + rng.standard_normal();
            s[(t, 0)] = a;
            s[(t, 1)] = b;
        }

        let meat = compute_hac_meat(s.as_ref(), HacKernel::QuadraticSpectral, Some(4))
            .expect("valid HAC meat");

        // Independently accumulate full-series 1..=n-1 QS meat with bw = 4.0.
        let mut expected = so_linalg::gram_xtx(s.as_ref()).expect("valid score matrix");
        for lag in 1..n {
            let w = hac_kernel_weight(HacKernel::QuadraticSpectral, (lag as f64) / 4.0);
            for i in 0..2 {
                for j in i..2 {
                    let mut g_ij = 0.0;
                    let mut g_ji = 0.0;
                    for t in lag..n {
                        g_ij += s[(t, i)] * s[(t - lag, j)];
                        g_ji += s[(t, j)] * s[(t - lag, i)];
                    }
                    let c = w * (g_ij + g_ji);
                    expected[(i, j)] += c;
                    if i != j {
                        expected[(j, i)] += c;
                    }
                }
            }
        }
        // Verify truncated L=4 sum would disagree noticeably while fixed meat matches full 1..=n-1!
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (meat[(i, j)] - expected[(i, j)]).abs() < 1e-12,
                    "QS fixed-lags meat({i},{j}) mismatch: got {}, expected {}",
                    meat[(i, j)],
                    expected[(i, j)]
                );
            }
        }
        // Bochner PSD check: all eigenvalues non-negative.
        let eig = SymEigSolver::factor(meat.as_ref()).expect("symeig");
        assert!(eig.eigenvalues().iter().all(|&lam| lam >= -1e-12));
    }

    #[test]
    fn bug_hac2_andrews_ar1_bandwidth_scale_equivariant_across_binary64_range() {
        let n = 60usize;
        let mut rng = SoRng::seed(202_605);
        let mut base = Mat::<f64>::zeros(n, 2);
        let mut u0 = 0.0_f64;
        let mut u1 = 0.0_f64;
        for t in 0..n {
            u0 = 0.65 * u0 + rng.standard_normal();
            u1 = 0.50 * u1 + rng.standard_normal();
            base[(t, 0)] = u0;
            base[(t, 1)] = 0.5 * u1;
        }

        for kernel in [
            HacKernel::Bartlett,
            HacKernel::Parzen,
            HacKernel::QuadraticSpectral,
        ] {
            let bw_ref = andrews_ar1_bandwidth(base.as_ref(), kernel);
            assert!(bw_ref > 0.5, "expected positive reference bw, got {bw_ref}");

            for scale in [1e-200_f64, 1e-90, 1e-15, 1e15, 1e90, 1e200] {
                let scaled = Mat::from_fn(n, 2, |i, j| base[(i, j)] * scale);
                let bw_sc = andrews_ar1_bandwidth(scaled.as_ref(), kernel);
                assert!(
                    (bw_sc - bw_ref).abs() <= 1e-12 * bw_ref,
                    "kernel={kernel:?}, scale={scale:e}: bw_sc={bw_sc} != bw_ref={bw_ref}"
                );
            }
        }

        // End-to-end compute_sandwich_vcov with auto QS across 1e-90..1e90 (where variance fits f64).
        let bread = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
        let req = VcovRequest::new(
            VcovKind::HAC {
                kernel: HacKernel::QuadraticSpectral,
                lags: None,
                small_sample_correction: false,
            },
            (n - 2) as f64,
        );
        let v_ref = compute_sandwich_vcov(bread.as_ref(), base.as_ref(), &req).expect("v_ref");
        for scale in [1e-90_f64, 1e-15, 1e15, 1e90] {
            let scaled = Mat::from_fn(n, 2, |i, j| base[(i, j)] * scale);
            let v_sc = compute_sandwich_vcov(bread.as_ref(), scaled.as_ref(), &req).expect("v_sc");
            for i in 0..2 {
                for j in 0..2 {
                    let unscaled = (v_sc[(i, j)] / scale) / scale;
                    assert!(
                        (unscaled - v_ref[(i, j)]).abs() <= 1e-12 * v_ref[(i, j)].abs().max(1.0),
                        "scale={scale:e} vcov({i},{j}): got {unscaled}, expected {}",
                        v_ref[(i, j)]
                    );
                }
            }
        }
    }
}
