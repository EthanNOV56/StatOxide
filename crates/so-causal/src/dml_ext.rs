//! Extended Double/Debiased Machine Learning (Wave B4 — `DoubleML+` & `EconML+`):
//!
//! - [`DmlLplr`]: Logistic Partially Linear Regression (Liu, Lin & Chernozhukov 2021) with
//!   double cross-fitting and `NuisanceSpace` / `Instrument` Neyman-orthogonal scores.
//! - [`DmlPlpr`]: Panel Partially Linear Regression (Clarke & Polselli 2025) supporting
//!   `Within`, `FirstDiff`, `CreMundlak`, and `CreNormal` transformations with unit-clustered
//!   cross-fitting and SEs.
//! - [`DmlPq`], [`DmlLpq`], [`DmlCvar`], [`DmlQte`]: Potential Quantiles, Local Potential
//!   Quantiles (IV), Conditional Value-at-Risk (Rockafellar–Uryasev), and synchronized
//!   Quantile Treatment Effects with weighted Silverman Gaussian KDE Jacobians.
//! - [`DmlApos`]: Multi-valued discrete Average Potential Outcomes with shared folds,
//!   [`PropensityProcessor`] integration, and sharp pairwise causal contrasts.
//! - [`DmlDidMulti`]: Multi-period staggered Difference-in-Differences $ATT(g, t)$ with
//!   `NeverTreated` / `NotYetTreated` controls and event-study / group / calendar aggregations.
//! - [`OrthoIv`]: Orthogonal Instrumental Variable CATE estimator (direct & optimal projection).
//! - [`DynamicDml`]: Multi-period sequential orthogonalization (Lewis & Syrgkanis 2021).
//! - [`RScorer`]: Nie & Wager (2021) R-loss CATE scoring, paired SEs, and softmax ensembling.
//!
//! Every estimator emits exact signed unit contributions into AutoInfer 2.0 via
//! `to_estimate(&Sample)` / `to_estimate_vec(&Sample)` backed by
//! [`Estimate::from_stage_contributions_two_part`].

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt;

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty,
    validate_positive,
};
use so_infer::{Estimate, EstimateVec, Sample, StageIdentity};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{
    ColPivQrSolver, LuSolver, Mat, MatRef, SvdSolver, col_ref_from_slice, col_to_vec, l2_norm,
    mat_scal_in_place, validate_finite_mat,
};
use so_optim::{brent_min_try, brent_root_try};
use so_special::{expit, logit};

use crate::doubleml::PlrScore;
use crate::propensity::{
    PropensityConfig, PropensityProcessor, empirical_quantile, normalize_ipw_single_arm,
};
use crate::utils::{
    append_col, build_folds, cross_fit_classifier, cross_fit_regressor, cross_fit_subset_regressor,
    hstack_mats, normal_crit, normal_two_sided_p, safe_gram_xtx, serde_mat, subset_mat,
    subset_slice, validate_alpha, validate_binary_slice, validate_vec_len, validate_x_and_y,
};

// ============================================================================
// Shared AutoInfer 2.0 Result Type & Linear Algebra Helpers
// ============================================================================

/// Unified fitted result for Wave B4 DoubleML+ / EconML+ estimators with exact AutoInfer 2.0
/// signed unit contributions and joint covariance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlExtResult {
    /// Canonical estimator identifier (e.g. `"dml_lplr"`, `"dml_qte"`).
    pub estimator_name: String,
    /// Human-readable parameter coordinate labels (length $P$).
    pub labels: Vec<String>,
    /// Point estimates $\hat{\theta} \in \mathbb{R}^P$.
    pub coef: Vec<f64>,
    /// Asymptotic standard errors (length $P$).
    pub std_error: Vec<f64>,
    /// Asymptotic $z$-statistics $\hat{\theta}_k / \widehat{\mathrm{SE}}_k$ (length $P$).
    pub t_stat: Vec<f64>,
    /// Two-sided asymptotic $p$-values (length $P$).
    pub p_value: Vec<f64>,
    /// Pointwise `(1 - alpha)` normal confidence intervals (length $P$).
    pub conf_int: Vec<ConfInt>,
    /// Joint asymptotic covariance matrix $\hat{V} \in \mathbb{R}^{P \times P}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Orthogonal score evaluations $\psi_k(W_i; \hat{\theta}, \hat{\eta})$ (shape `P x n_units`).
    pub psi: Vec<Vec<f64>>,
    /// Empirical score Jacobian $\hat{J} \in \mathbb{R}^{P \times P}$.
    #[serde(with = "serde_mat")]
    pub jacobian: Mat<f64>,
    /// Exact AutoInfer 2.0 signed unit contributions $c_{i,k} = -\frac{1}{N}(\hat{J}^{-1}\psi_i)_k$
    /// (shape `P x n_units`), zero-filled outside active subsets.
    pub unit_contributions: Vec<Vec<f64>>,
    /// Raw observation count used to fit the model.
    pub n_obs: usize,
    /// Number of root inference units aligned with `unit_contributions`.
    pub n_units: usize,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
}

impl DmlExtResult {
    /// Convenience accessor for the leading scalar point estimate (`coef[0]`).
    #[must_use]
    pub fn estimate(&self) -> f64 {
        self.coef.first().copied().unwrap_or(0.0)
    }

    /// Convenience accessor for the leading scalar standard error (`std_error[0]`).
    #[must_use]
    pub fn se(&self) -> f64 {
        self.std_error.first().copied().unwrap_or(0.0)
    }

    /// Convert coordinate `index` into a composable AutoInfer 2.0 [`Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index` is out of bounds or `sample.n_units() != self.n_units`.
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.coef.len() {
            return Err(SoError::InvalidInput(format!(
                "{}::to_estimate_at: index {index} out of bounds for {} coordinate(s)",
                self.estimator_name,
                self.coef.len()
            )));
        }
        let rows = sample.rows();
        let stage = StageIdentity::new();
        Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            &self.estimator_name,
            self.coef[index],
            0.0,
            0.0,
            &self.unit_contributions[index],
            &self.labels[index],
        )
    }

    /// Convert coordinate `0` into a composable AutoInfer 2.0 [`Estimate`] aligned to `sample`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if this result is empty or `sample.n_units() != self.n_units`.
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.to_estimate_at(sample, 0)
    }

    /// Convert all coordinates into a joint AutoInfer 2.0 [`EstimateVec`] sharing one
    /// [`StageIdentity`] token so cross-coordinate covariances are exact.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `sample.n_units() != self.n_units` or contributions are invalid.
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let rows = sample.rows();
        let stage = StageIdentity::new();
        let mut ests = Vec::with_capacity(self.coef.len());
        for k in 0..self.coef.len() {
            let est = Estimate::from_stage_contributions_two_part(
                &rows,
                &stage,
                &self.estimator_name,
                self.coef[k],
                0.0,
                0.0,
                &self.unit_contributions[k],
                &self.labels[k],
            )?;
            ests.push(est);
        }
        EstimateVec::new(ests)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for DmlExtResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== {} (n_obs={}, n_units={}, alpha={:.3}) ===",
            self.estimator_name, self.n_obs, self.n_units, self.alpha
        )?;
        writeln!(
            f,
            "{:<24} {:>12} {:>12} {:>10} {:>10} {:>24}",
            "parameter", "coef", "std_err", "z", "p_value", "conf_int"
        )?;
        for k in 0..self.coef.len() {
            let ci = &self.conf_int[k];
            writeln!(
                f,
                "{:<24} {:>12.6} {:>12.6} {:>10.4} {:>10.4} [{:>10.5}, {:>10.5}]",
                self.labels[k],
                self.coef[k],
                self.std_error[k],
                self.t_stat[k],
                self.p_value[k],
                ci.lower,
                ci.upper
            )?;
        }
        Ok(())
    }
}

/// Invert a validated $p \times p$ score Jacobian $\hat{J}$, rejecting near-singular matrices.
fn invert_jacobian(j_mat: MatRef<'_, f64>, context: &str) -> SoResult<Mat<f64>> {
    let p = j_mat.nrows();
    if p == 0 || j_mat.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: format!("{context} Jacobian"),
            expected: p,
            actual: j_mat.ncols(),
        });
    }
    validate_finite_mat(context, j_mat)?;
    if p == 1 {
        let j00 = j_mat[(0, 0)];
        if !j00.is_finite() || j00.abs() <= 1e-12 {
            return Err(SoError::SingularMatrix(format!(
                "{context}: scalar score Jacobian {j00:.3e} is singular"
            )));
        }
        return Ok(Mat::from_fn(1, 1, |_, _| 1.0 / j00));
    }
    let svd = SvdSolver::factor_thin(j_mat)?;
    let svals = svd.singular_values();
    let smax = svals[0];
    let smin = svals[p - 1];
    if !smax.is_finite() || !smin.is_finite() || smax <= 0.0 || smin <= (p as f64) * 1e-12 * smax {
        return Err(SoError::SingularMatrix(format!(
            "{context}: score Jacobian is singular or ill-conditioned (smin={smin:.3e}, smax={smax:.3e})"
        )));
    }
    let lu = LuSolver::factor(j_mat)?;
    lu.inverse()
}

/// Compute HC0 or one-way cluster-robust covariance directly from unit contributions `c` ($P \times N$).
fn vcov_from_contributions(
    unit_contributions: &[Vec<f64>],
    clusters: Option<&[usize]>,
    context: &str,
) -> SoResult<Mat<f64>> {
    let p = unit_contributions.len();
    if p == 0 {
        return Err(SoError::InvalidInput(format!(
            "{context}: empty parameter vector"
        )));
    }
    let n = unit_contributions[0].len();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let c_mat = Mat::from_fn(n, p, |i, k| unit_contributions[k][i]);
    match clusters {
        None => safe_gram_xtx(c_mat.as_ref()),
        Some(cl) => {
            validate_vec_len(&format!("{context} clusters"), cl.len(), n)?;
            let (_, grouped) = so_linalg::group_sum_rows(c_mat.as_ref(), cl)?;
            let g = grouped.nrows();
            if g < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("{context} clustered variance"),
                    required: 2,
                    actual: g,
                });
            }
            let gf = g as f64;
            let mut m = safe_gram_xtx(grouped.as_ref())?;
            mat_scal_in_place(gf / (gf - 1.0), m.as_mut())?;
            Ok(m)
        }
    }
}

/// Assemble a complete [`DmlExtResult`] from estimates, unit contributions, scores, and Jacobian.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal assembler bundling all validated DML result arrays"
)]
fn assemble_dml_ext_result(
    estimator_name: &str,
    labels: Vec<String>,
    coef: Vec<f64>,
    psi: Vec<Vec<f64>>,
    jacobian: Mat<f64>,
    unit_contributions: Vec<Vec<f64>>,
    clusters: Option<&[usize]>,
    n_obs: usize,
    alpha: f64,
) -> SoResult<DmlExtResult> {
    let p = coef.len();
    let n_units = unit_contributions.first().map_or(0, Vec::len);
    let vcov = vcov_from_contributions(&unit_contributions, clusters, estimator_name)?;
    let crit = normal_crit(alpha);
    let mut std_error = Vec::with_capacity(p);
    let mut t_stat = Vec::with_capacity(p);
    let mut p_value = Vec::with_capacity(p);
    let mut conf_int = Vec::with_capacity(p);

    for k in 0..p {
        let se = vcov[(k, k)].max(0.0).sqrt();
        let est = coef[k];
        let z = if se > 0.0 {
            est / se
        } else if est.abs() <= 1e-15 {
            0.0
        } else {
            f64::INFINITY * est.signum()
        };
        let pval = normal_two_sided_p(z);
        let half = crit * se;
        std_error.push(se);
        t_stat.push(z);
        p_value.push(pval);
        conf_int.push(ConfInt::new(est - half, est + half, 1.0 - alpha)?);
    }

    Ok(DmlExtResult {
        estimator_name: estimator_name.to_owned(),
        labels,
        coef,
        std_error,
        t_stat,
        p_value,
        conf_int,
        vcov,
        psi,
        jacobian,
        unit_contributions,
        n_obs,
        n_units,
        alpha,
    })
}

/// Compute exact signed unit contributions $c_{i,k} = -\frac{1}{n}\sum_l (\hat{J}^{-1})_{k,l} \psi_l(W_i)$.
fn contributions_from_psi(psi: &[Vec<f64>], j_inv: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let p = psi.len();
    let n = psi.first().map_or(0, Vec::len);
    let scale = -1.0 / (n.max(1) as f64);
    let mut c = vec![vec![0.0_f64; n]; p];
    for k in 0..p {
        for i in 0..n {
            let mut acc = 0.0_f64;
            for l in 0..p {
                acc += j_inv[(k, l)] * psi[l][i];
            }
            c[k][i] = scale * acc;
        }
    }
    c
}

// ============================================================================
// 1. DmlLplr — Logistic Partially Linear Regression (Liu, Lin & Chernozhukov 2021)
// ============================================================================

/// Neyman-orthogonal score variant for [`DmlLplr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LplrScore {
    /// Nuisance-space orthogonal score using $\mathbb{E}[D \mid X, Y = 0]$ (default).
    #[default]
    NuisanceSpace,
    /// Weighted-instrument score using $w_i = \hat{M}_i(1 - \hat{M}_i)$.
    Instrument,
}

/// Configuration for [`DmlLplr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlLplrConfig {
    /// Orthogonal score variant (`NuisanceSpace` or `Instrument`).
    pub score: LplrScore,
    /// Number of outer cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Number of inner cross-fitting folds $K_{\text{inner}} \ge 2$ (default `5`).
    pub n_folds_inner: usize,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster IDs (length $n$) for cluster-grouped cross-fitting & SEs.
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlLplrConfig {
    fn default() -> Self {
        Self {
            score: LplrScore::NuisanceSpace,
            n_folds: 5,
            n_folds_inner: 5,
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlLplrConfig {
    /// Create a fluent [`DmlLplrConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlLplrConfigBuilder {
        DmlLplrConfigBuilder::default()
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlLplrConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        if self.n_folds_inner < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlLplrConfig::n_folds_inner must be >= 2, got {}",
                self.n_folds_inner
            )));
        }
        validate_alpha("DmlLplrConfig", self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len("DmlLplrConfig clusters", cl.len(), n)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlLplrConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlLplrConfigBuilder {
    config: DmlLplrConfig,
}

impl DmlLplrConfigBuilder {
    /// Set score variant (`NuisanceSpace` or `Instrument`).
    #[must_use]
    pub fn with_score(mut self, score: LplrScore) -> Self {
        self.config.score = score;
        self
    }

    /// Set outer cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set inner cross-fitting folds.
    #[must_use]
    pub fn with_n_folds_inner(mut self, n_folds_inner: usize) -> Self {
        self.config.n_folds_inner = n_folds_inner;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set optional cluster identifiers.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Vec<usize>>) -> Self {
        self.config.clusters = clusters;
        self
    }
}

impl ConfigBuilder for DmlLplrConfigBuilder {
    type Config = DmlLplrConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlLplrConfig::n_folds must be >= 2, got {}",
                self.config.n_folds
            )));
        }
        if self.config.n_folds_inner < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlLplrConfig::n_folds_inner must be >= 2, got {}",
                self.config.n_folds_inner
            )));
        }
        validate_alpha("DmlLplrConfig", self.config.alpha)?;
        Ok(self.config)
    }
}

/// Logistic Partially Linear Regression DoubleML estimator (Liu, Lin & Chernozhukov 2021).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlLplr;

impl DmlLplr {
    /// Create a fluent [`DmlLplrConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlLplrConfigBuilder {
        DmlLplrConfigBuilder::default()
    }

    /// Fit [`DmlLplr`] for binary outcome $Y \in \{0, 1\}$, continuous/binary treatment $D$,
    /// and confounders $X$.
    ///
    /// Nuisance learners:
    /// - `ml_m_prob`: binary classifier for $M_0(D, X) = \mathbb{P}(Y = 1 \mid D, X)$
    /// - `ml_a`: regressor for $a_0(X) = \mathbb{E}[D \mid X]$
    /// - `ml_t`: regressor for $t_0(X) = \mathbb{E}[\operatorname{logit}(M_0(D, X)) \mid X]$
    /// - `ml_m`: regressor for $D$ on $X$ (on $\{Y=0\}$ for `NuisanceSpace`, or weighted by
    ///   $\hat{M}(1 - \hat{M})$ for `Instrument`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient observations, or singular Jacobian.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML LPLR signature requiring y, d, x, four nuisance learners, and config"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_m_prob: &dyn ClassifierFactory,
        ml_a: &dyn RegressorFactory,
        ml_t: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        config: &DmlLplrConfig,
    ) -> SoResult<DmlExtResult> {
        let (n, _) = validate_x_and_y("DmlLplr::fit", x, y)?;
        validate_binary_slice("DmlLplr::fit y", y)?;
        validate_vec_len("DmlLplr::fit d", d.len(), n)?;
        validate_finite_slice("DmlLplr::fit d", d)?;
        config.validate(n)?;

        let dx = append_col(x, d);
        let y_strata: Vec<i32> = y.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mut master_rng = SoRng::seed(config.seed);
        let outer_folds = build_folds(
            n,
            config.n_folds,
            Some(&y_strata),
            config.clusters.as_deref(),
            &mut master_rng,
        )?;

        let mut r_hat = vec![0.0_f64; n];
        let mut d_tilde = vec![0.0_f64; n];
        let mut beta_pilot = vec![0.0_f64; n];

        let outer_streams = master_rng.split_streams(outer_folds.len());
        for (val_rows, mut fold_rng) in outer_folds.iter().zip(outer_streams) {
            let mut is_val = vec![false; n];
            for &idx in val_rows {
                is_val[idx] = true;
            }
            let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
            let n_tr = train_rows.len();
            if n_tr < config.n_folds_inner.max(4) {
                return Err(SoError::InsufficientObservations {
                    context: "DmlLplr outer training fold".to_owned(),
                    required: config.n_folds_inner.max(4),
                    actual: n_tr,
                });
            }

            let x_tr = subset_mat(x, &train_rows);
            let dx_tr = subset_mat(dx.as_ref(), &train_rows);
            let y_tr = subset_slice(y, &train_rows);
            let d_tr = subset_slice(d, &train_rows);
            let x_val = subset_mat(x, val_rows);
            let dx_val = subset_mat(dx.as_ref(), val_rows);

            let tr_strata: Vec<i32> = y_tr.iter().map(|&v| i32::from(v >= 0.5)).collect();
            let tr_clusters: Option<Vec<usize>> = config
                .clusters
                .as_ref()
                .map(|cl| train_rows.iter().map(|&i| cl[i]).collect());
            let inner_folds = build_folds(
                n_tr,
                config.n_folds_inner,
                Some(&tr_strata),
                tr_clusters.as_deref(),
                &mut fold_rng,
            )?;

            let mut m_oof_tr = vec![0.0_f64; n_tr];
            let mut a_oof_tr = vec![0.0_f64; n_tr];
            let mut m_val_avg = vec![0.0_f64; val_rows.len()];
            let mut a_val_avg = vec![0.0_f64; val_rows.len()];

            let inner_streams = fold_rng.split_streams(inner_folds.len());
            let k_in = inner_folds.len() as f64;
            for (in_val, in_rng) in inner_folds.iter().zip(inner_streams) {
                let mut is_in_val = vec![false; n_tr];
                for &idx in in_val {
                    is_in_val[idx] = true;
                }
                let in_tr: Vec<usize> = (0..n_tr).filter(|&i| !is_in_val[i]).collect();
                if in_tr.len() < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "DmlLplr inner training fold".to_owned(),
                        required: 2,
                        actual: in_tr.len(),
                    });
                }

                let dx_in_tr = subset_mat(dx_tr.as_ref(), &in_tr);
                let x_in_tr = subset_mat(x_tr.as_ref(), &in_tr);
                let y_in_tr = subset_slice(&y_tr, &in_tr);
                let d_in_tr = subset_slice(&d_tr, &in_tr);
                let dx_in_val = subset_mat(dx_tr.as_ref(), in_val);
                let x_in_val = subset_mat(x_tr.as_ref(), in_val);

                let n_pos = y_in_tr.iter().filter(|&&v| v >= 0.5).count();
                if n_pos == 0 || n_pos == y_in_tr.len() {
                    let c_p = ((n_pos as f64) / (y_in_tr.len() as f64)).clamp(1e-8, 1.0 - 1e-8);
                    for &idx in in_val {
                        m_oof_tr[idx] = c_p;
                    }
                    for slot in &mut m_val_avg {
                        *slot += c_p / k_in;
                    }
                } else {
                    let m_fit = ml_m_prob.fit(
                        dx_in_tr.as_ref(),
                        &y_in_tr,
                        None,
                        in_rng.seed_value().wrapping_add(1),
                    )?;
                    let p_in = m_fit.predict_proba(dx_in_val.as_ref())?;
                    for (&idx, p) in in_val.iter().zip(p_in) {
                        m_oof_tr[idx] = p.clamp(1e-8, 1.0 - 1e-8);
                    }
                    let p_out = m_fit.predict_proba(dx_val.as_ref())?;
                    for (slot, p) in m_val_avg.iter_mut().zip(p_out) {
                        *slot += p.clamp(1e-8, 1.0 - 1e-8) / k_in;
                    }
                }

                let a_fit = ml_a.fit(
                    x_in_tr.as_ref(),
                    &d_in_tr,
                    None,
                    in_rng.seed_value().wrapping_add(2),
                )?;
                let a_in = a_fit.predict(x_in_val.as_ref())?;
                for (&idx, a_val) in in_val.iter().zip(a_in) {
                    a_oof_tr[idx] = a_val;
                }
                let a_out = a_fit.predict(x_val.as_ref())?;
                for (slot, a_val) in a_val_avg.iter_mut().zip(a_out) {
                    *slot += a_val / k_in;
                }
            }

            let w_tr: Vec<f64> = m_oof_tr
                .iter()
                .map(|&p| logit(p.clamp(1e-8, 1.0 - 1e-8)))
                .collect();
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for i in 0..n_tr {
                let d_res = d_tr[i] - a_oof_tr[i];
                num += d_res * w_tr[i];
                den += d_res * d_res;
            }
            if !den.is_finite() || den <= 1e-12 {
                return Err(SoError::SingularMatrix(
                    "DmlLplr: residualized treatment variance is near zero in outer fold"
                        .to_owned(),
                ));
            }
            let beta_k = num / den;

            let t_fit = ml_t.fit(
                x_tr.as_ref(),
                &w_tr,
                None,
                fold_rng.seed_value().wrapping_add(3),
            )?;
            let t_val = t_fit.predict(x_val.as_ref())?;

            let m_val_preds = match config.score {
                LplrScore::NuisanceSpace => {
                    let y0_rows: Vec<usize> = (0..n_tr).filter(|&i| y_tr[i] < 0.5).collect();
                    if y0_rows.len() < 2 {
                        return Err(SoError::InsufficientObservations {
                            context: "DmlLplr NuisanceSpace Y=0 training subset".to_owned(),
                            required: 2,
                            actual: y0_rows.len(),
                        });
                    }
                    let x_y0 = subset_mat(x_tr.as_ref(), &y0_rows);
                    let d_y0 = subset_slice(&d_tr, &y0_rows);
                    let m_fit = ml_m.fit(
                        x_y0.as_ref(),
                        &d_y0,
                        None,
                        fold_rng.seed_value().wrapping_add(4),
                    )?;
                    m_fit.predict(x_val.as_ref())?
                }
                LplrScore::Instrument => {
                    let weights_tr: Vec<f64> = m_oof_tr
                        .iter()
                        .map(|&p| (p * (1.0 - p)).max(1e-8))
                        .collect();
                    let m_fit = ml_m.fit(
                        x_tr.as_ref(),
                        &d_tr,
                        Some(&weights_tr),
                        fold_rng.seed_value().wrapping_add(4),
                    )?;
                    m_fit.predict(x_val.as_ref())?
                }
            };

            for (loc_idx, &row_idx) in val_rows.iter().enumerate() {
                beta_pilot[row_idx] = beta_k;
                r_hat[row_idx] = t_val[loc_idx] - beta_k * a_val_avg[loc_idx];
                d_tilde[row_idx] = d[row_idx] - m_val_preds[loc_idx];
            }
        }

        let eval_score_and_deriv = |theta: f64| -> (f64, f64) {
            let mut s_sum = 0.0_f64;
            let mut j_sum = 0.0_f64;
            let nf = n as f64;
            match config.score {
                LplrScore::NuisanceSpace => {
                    for i in 0..n {
                        let ri = r_hat[i].clamp(-500.0, 500.0);
                        let exp_neg_td = (-theta * d[i]).clamp(-500.0, 500.0).exp();
                        let em_r = expit(-ri);
                        let ep_r = expit(ri);
                        s_sum += d_tilde[i] * (em_r * y[i] * exp_neg_td - (1.0 - y[i]) * ep_r);
                        j_sum += -em_r * d_tilde[i] * d[i] * y[i] * exp_neg_td;
                    }
                }
                LplrScore::Instrument => {
                    for i in 0..n {
                        let lin = (theta * d[i] + r_hat[i]).clamp(-500.0, 500.0);
                        let pi = expit(lin);
                        s_sum += (y[i] - pi) * d_tilde[i];
                        j_sum += -d[i] * d_tilde[i] * pi * (1.0 - pi);
                    }
                }
            }
            (s_sum / nf, j_sum / nf)
        };

        let theta_init = beta_pilot.iter().sum::<f64>() / (n as f64);
        let mut theta = theta_init;
        let mut converged = false;
        for _ in 0..80 {
            let (f_val, df_val) = eval_score_and_deriv(theta);
            if !f_val.is_finite() || !df_val.is_finite() {
                break;
            }
            if f_val.abs() <= 1e-11 {
                converged = true;
                break;
            }
            if df_val.abs() <= 1e-14 {
                break;
            }
            let raw_step = (-f_val / df_val).clamp(-5.0, 5.0);
            let mut step = raw_step;
            let mut accepted = false;
            for _ in 0..30 {
                let cand = theta + step;
                let (f_try, _) = eval_score_and_deriv(cand);
                if f_try.is_finite() && f_try.abs() < f_val.abs() {
                    theta = cand;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                break;
            }
            if step.abs() <= 1e-12 {
                let (f_chk, _) = eval_score_and_deriv(theta);
                converged = f_chk.abs() <= 1e-8;
                break;
            }
        }

        if !converged {
            let mut bracketed = None;
            for radius in [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0] {
                let a = theta_init - radius;
                let b = theta_init + radius;
                let (fa, _) = eval_score_and_deriv(a);
                let (fb, _) = eval_score_and_deriv(b);
                if fa.is_finite() && fb.is_finite() && fa * fb <= 0.0 {
                    bracketed = Some((a, b));
                    break;
                }
            }
            if let Some((a, b)) = bracketed {
                theta = brent_root_try(|t| Ok(eval_score_and_deriv(t).0), a, b, 1e-11, 200)?;
            } else {
                let (f_chk, _) = eval_score_and_deriv(theta);
                if !f_chk.is_finite() || f_chk.abs() > 1e-5 {
                    return Err(SoError::ConvergenceFailure {
                        algorithm: "DmlLplr".to_owned(),
                        iterations: 80,
                        detail: format!(
                            "failed to bracket or solve LPLR score equation (residual={f_chk:.3e})"
                        ),
                    });
                }
            }
        }

        let mut psi_vec = Vec::with_capacity(n);
        let mut j_sum = 0.0_f64;
        match config.score {
            LplrScore::NuisanceSpace => {
                for i in 0..n {
                    let ri = r_hat[i].clamp(-500.0, 500.0);
                    let exp_neg_td = (-theta * d[i]).clamp(-500.0, 500.0).exp();
                    let em_r = expit(-ri);
                    let ep_r = expit(ri);
                    psi_vec.push(d_tilde[i] * (em_r * y[i] * exp_neg_td - (1.0 - y[i]) * ep_r));
                    j_sum += -em_r * d_tilde[i] * d[i] * y[i] * exp_neg_td;
                }
            }
            LplrScore::Instrument => {
                for i in 0..n {
                    let lin = (theta * d[i] + r_hat[i]).clamp(-500.0, 500.0);
                    let pi = expit(lin);
                    psi_vec.push((y[i] - pi) * d_tilde[i]);
                    j_sum += -d[i] * d_tilde[i] * pi * (1.0 - pi);
                }
            }
        }
        let j_mean = j_sum / (n as f64);
        let jacobian = Mat::from_fn(1, 1, |_, _| j_mean);
        let j_inv = invert_jacobian(jacobian.as_ref(), "DmlLplr")?;
        let psi = vec![psi_vec];
        let contribs = contributions_from_psi(&psi, j_inv.as_ref());

        assemble_dml_ext_result(
            "dml_lplr",
            vec!["theta".to_owned()],
            vec![theta],
            psi,
            jacobian,
            contribs,
            config.clusters.as_deref(),
            n,
            config.alpha,
        )
    }
}

// ============================================================================
// 2. DmlPlpr — Panel Partially Linear Regression (Clarke & Polselli 2025)
// ============================================================================

/// Panel fixed-effects / correlated-random-effects transformation for [`DmlPlpr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlprTransform {
    /// Within-group demeaning $\tilde{Z}_{it} = Z_{it} - \bar{Z}_{i\cdot} + \bar{Z}_{\cdot\cdot}$
    /// (`wg-approx`, default).
    #[default]
    Within,
    /// Exact consecutive-period first differencing (`fd-exact`) with $[X_{it}, X_{i,t-1}]$.
    FirstDiff,
    /// Correlated Random Effects with exact Mundlak post-cross-fit shift (`cre-general`).
    CreMundlak,
    /// Correlated Random Effects with unit-mean treatment appended to treatment nuisance (`cre-normal`).
    CreNormal,
}

/// Configuration for [`DmlPlpr`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlPlprConfig {
    /// Panel transformation (`Within`, `FirstDiff`, `CreMundlak`, or `CreNormal`).
    pub transform: PlprTransform,
    /// PLR score (`PartiallingOut` or `IvType`).
    pub score: PlrScore,
    /// Number of unit-grouped cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for DmlPlprConfig {
    fn default() -> Self {
        Self {
            transform: PlprTransform::Within,
            score: PlrScore::PartiallingOut,
            n_folds: 5,
            alpha: 0.05,
            seed: 42,
        }
    }
}

impl DmlPlprConfig {
    /// Create a fluent [`DmlPlprConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlPlprConfigBuilder {
        DmlPlprConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlPlprConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        validate_alpha("DmlPlprConfig", self.alpha)
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlPlprConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlPlprConfigBuilder {
    config: DmlPlprConfig,
}

impl DmlPlprConfigBuilder {
    /// Set panel transformation.
    #[must_use]
    pub fn with_transform(mut self, transform: PlprTransform) -> Self {
        self.config.transform = transform;
        self
    }

    /// Set PLR score variant (`PartiallingOut` or `IvType`).
    #[must_use]
    pub fn with_score(mut self, score: PlrScore) -> Self {
        self.config.score = score;
        self
    }

    /// Set number of unit-grouped cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for DmlPlprConfigBuilder {
    type Config = DmlPlprConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Panel Partially Linear Regression DoubleML estimator (Clarke & Polselli 2025).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPlpr;

impl DmlPlpr {
    /// Create a fluent [`DmlPlprConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlPlprConfigBuilder {
        DmlPlprConfigBuilder::default()
    }

    /// Fit [`DmlPlpr`] on panel data `(y, d, x, unit_ids, time_ids)`.
    ///
    /// Singleton units ($T_i = 1$) are automatically dropped; cross-fitting folds and
    /// standard errors are always cluster-grouped by `unit_ids`. Emitted `unit_contributions`
    /// are aligned to the original `n_raw` panel rows (zero-filled on dropped rows) so
    /// [`DmlExtResult::to_estimate`] composes seamlessly with root panel [`Sample`]s.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, duplicate `(unit_id, time_id)` pairs,
    /// insufficient multi-period units, or singular score Jacobian.
    #[allow(
        clippy::too_many_arguments,
        reason = "Panel DoubleML signature accepting y, d, x, unit_ids, time_ids, nuisance learners, and config"
    )]
    pub fn fit(
        y: &[f64],
        d: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        unit_ids: &[usize],
        time_ids: &[i64],
        ml_l: &dyn RegressorFactory,
        ml_m: &dyn RegressorFactory,
        config: &DmlPlprConfig,
    ) -> SoResult<DmlExtResult> {
        config.validate()?;
        let (n_raw, p_x) = validate_x_and_y("DmlPlpr::fit", x, y)?;
        let p_d = d.ncols();
        if d.nrows() != n_raw || p_d == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DmlPlpr::fit d".to_owned(),
                expected: n_raw,
                actual: d.nrows(),
            });
        }
        validate_finite_mat("DmlPlpr::fit d", d)?;
        validate_vec_len("DmlPlpr::fit unit_ids", unit_ids.len(), n_raw)?;
        validate_vec_len("DmlPlpr::fit time_ids", time_ids.len(), n_raw)?;

        // Group rows by unit_id sorted by time_id; drop singletons (T_i == 1).
        let mut by_unit: BTreeMap<usize, Vec<(i64, usize)>> = BTreeMap::new();
        for i in 0..n_raw {
            by_unit
                .entry(unit_ids[i])
                .or_default()
                .push((time_ids[i], i));
        }
        let mut global_times = BTreeSet::new();
        for rows in by_unit.values_mut() {
            rows.sort_by_key(|&(t, _)| t);
            for w in rows.windows(2) {
                if w[0].0 == w[1].0 {
                    return Err(SoError::InvalidInput(format!(
                        "DmlPlpr::fit: duplicate (unit_id, time_id) at time {}",
                        w[0].0
                    )));
                }
            }
            for &(t, _) in rows.iter() {
                global_times.insert(t);
            }
        }
        let time_rank: BTreeMap<i64, usize> = global_times
            .into_iter()
            .enumerate()
            .map(|(rk, t)| (t, rk))
            .collect();

        // Keep non-singleton units.
        let active_units: Vec<(usize, Vec<(i64, usize)>)> = by_unit
            .into_iter()
            .filter(|(_, rows)| rows.len() >= 2)
            .collect();
        if active_units.len() < config.n_folds {
            return Err(SoError::InsufficientObservations {
                context: "DmlPlpr non-singleton panel units".to_owned(),
                required: config.n_folds,
                actual: active_units.len(),
            });
        }

        // Build transformed dataset.
        let mut y_tilde: Vec<f64> = Vec::new();
        let mut d_tilde_cols: Vec<Vec<f64>> = vec![Vec::new(); p_d];
        let mut x_tilde_rows: Vec<Vec<f64>> = Vec::new();
        let mut d_bar_cols: Vec<Vec<f64>> = vec![Vec::new(); p_d];
        let mut active_orig_idx: Vec<usize> = Vec::new();
        let mut active_unit_codes: Vec<usize> = Vec::new();

        match config.transform {
            PlprTransform::FirstDiff => {
                for (u_code, (_, rows)) in active_units.iter().enumerate() {
                    for w in rows.windows(2) {
                        let (t_prev, i_prev) = w[0];
                        let (t_cur, i_cur) = w[1];
                        if time_rank.get(&t_cur).copied() != time_rank.get(&t_prev).map(|&r| r + 1)
                        {
                            continue;
                        }
                        y_tilde.push(y[i_cur] - y[i_prev]);
                        for k in 0..p_d {
                            d_tilde_cols[k].push(d[(i_cur, k)] - d[(i_prev, k)]);
                        }
                        let mut x_row = Vec::with_capacity(2 * p_x);
                        for j in 0..p_x {
                            x_row.push(x[(i_cur, j)]);
                        }
                        for j in 0..p_x {
                            x_row.push(x[(i_prev, j)]);
                        }
                        x_tilde_rows.push(x_row);
                        active_orig_idx.push(i_cur);
                        active_unit_codes.push(u_code);
                    }
                }
            }
            PlprTransform::Within => {
                let mut total_rows = 0usize;
                let mut y_grand = 0.0_f64;
                let mut d_grand = vec![0.0_f64; p_d];
                let mut x_grand = vec![0.0_f64; p_x];
                for (_, rows) in &active_units {
                    for &(_, idx) in rows {
                        total_rows += 1;
                        y_grand += y[idx];
                        for k in 0..p_d {
                            d_grand[k] += d[(idx, k)];
                        }
                        for j in 0..p_x {
                            x_grand[j] += x[(idx, j)];
                        }
                    }
                }
                let trf = total_rows as f64;
                y_grand /= trf;
                for v in &mut d_grand {
                    *v /= trf;
                }
                for v in &mut x_grand {
                    *v /= trf;
                }

                for (u_code, (_, rows)) in active_units.iter().enumerate() {
                    let ti = rows.len() as f64;
                    let y_mean = rows.iter().map(|&(_, idx)| y[idx]).sum::<f64>() / ti;
                    let d_mean: Vec<f64> = (0..p_d)
                        .map(|k| rows.iter().map(|&(_, idx)| d[(idx, k)]).sum::<f64>() / ti)
                        .collect();
                    let x_mean: Vec<f64> = (0..p_x)
                        .map(|j| rows.iter().map(|&(_, idx)| x[(idx, j)]).sum::<f64>() / ti)
                        .collect();
                    for &(_, idx) in rows {
                        y_tilde.push(y[idx] - y_mean + y_grand);
                        for k in 0..p_d {
                            d_tilde_cols[k].push(d[(idx, k)] - d_mean[k] + d_grand[k]);
                        }
                        let mut x_row = Vec::with_capacity(p_x);
                        for j in 0..p_x {
                            x_row.push(x[(idx, j)] - x_mean[j] + x_grand[j]);
                        }
                        x_tilde_rows.push(x_row);
                        active_orig_idx.push(idx);
                        active_unit_codes.push(u_code);
                    }
                }
            }
            PlprTransform::CreMundlak | PlprTransform::CreNormal => {
                for (u_code, (_, rows)) in active_units.iter().enumerate() {
                    let ti = rows.len() as f64;
                    let d_mean: Vec<f64> = (0..p_d)
                        .map(|k| rows.iter().map(|&(_, idx)| d[(idx, k)]).sum::<f64>() / ti)
                        .collect();
                    let x_mean: Vec<f64> = (0..p_x)
                        .map(|j| rows.iter().map(|&(_, idx)| x[(idx, j)]).sum::<f64>() / ti)
                        .collect();
                    for &(_, idx) in rows {
                        y_tilde.push(y[idx]);
                        for k in 0..p_d {
                            d_tilde_cols[k].push(d[(idx, k)]);
                            d_bar_cols[k].push(d_mean[k]);
                        }
                        let mut x_row = Vec::with_capacity(2 * p_x);
                        for j in 0..p_x {
                            x_row.push(x[(idx, j)]);
                        }
                        x_row.extend_from_slice(&x_mean);
                        x_tilde_rows.push(x_row);
                        active_orig_idx.push(idx);
                        active_unit_codes.push(u_code);
                    }
                }
            }
        }

        let n_eff = y_tilde.len();
        if n_eff < config.n_folds * 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlPlpr transformed observations".to_owned(),
                required: config.n_folds * 2,
                actual: n_eff,
            });
        }
        let p_xt = x_tilde_rows[0].len();
        let x_l_mat = Mat::from_fn(n_eff, p_xt, |i, j| x_tilde_rows[i][j]);

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n_eff,
            config.n_folds,
            None,
            Some(&active_unit_codes),
            &mut rng,
        )?;

        let l_hat = cross_fit_regressor(
            x_l_mat.as_ref(),
            &y_tilde,
            &folds,
            ml_l,
            config.seed.wrapping_add(1),
        )?;
        let u_resid: Vec<f64> = y_tilde
            .iter()
            .zip(l_hat.iter())
            .map(|(&yi, &li)| yi - li)
            .collect();

        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(p_d);
        for k in 0..p_d {
            let mut m_hat = match config.transform {
                PlprTransform::CreNormal => {
                    let x_mk = append_col(x_l_mat.as_ref(), &d_bar_cols[k]);
                    cross_fit_regressor(
                        x_mk.as_ref(),
                        &d_tilde_cols[k],
                        &folds,
                        ml_m,
                        config.seed.wrapping_add(10 + k as u64),
                    )?
                }
                _ => cross_fit_regressor(
                    x_l_mat.as_ref(),
                    &d_tilde_cols[k],
                    &folds,
                    ml_m,
                    config.seed.wrapping_add(10 + k as u64),
                )?,
            };

            if matches!(config.transform, PlprTransform::CreMundlak) {
                // Exact Mundlak shift: m*_{it} = m_raw_{it} + d_bar_i - mean_s(m_raw_{is}).
                let mut sum_m: BTreeMap<usize, (f64, usize)> = BTreeMap::new();
                for i in 0..n_eff {
                    let entry = sum_m.entry(active_unit_codes[i]).or_insert((0.0, 0));
                    entry.0 += m_hat[i];
                    entry.1 += 1;
                }
                for i in 0..n_eff {
                    if let Some(&(s, cnt)) = sum_m.get(&active_unit_codes[i]) {
                        let m_bar_i = s / (cnt as f64);
                        m_hat[i] = m_hat[i] + d_bar_cols[k][i] - m_bar_i;
                    }
                }
            }

            let vk: Vec<f64> = d_tilde_cols[k]
                .iter()
                .zip(m_hat.iter())
                .map(|(&di, &mi)| di - mi)
                .collect();
            v_cols.push(vk);
        }

        let nf = n_eff as f64;
        // Partialling-out solution (always computed; also serves as pilot for IvType).
        let mut j_po = Mat::<f64>::zeros(p_d, p_d);
        let mut b_po = vec![0.0_f64; p_d];
        for r in 0..p_d {
            for c in 0..p_d {
                let mut acc = 0.0_f64;
                for i in 0..n_eff {
                    acc += -v_cols[r][i] * v_cols[c][i];
                }
                j_po[(r, c)] = acc / nf;
            }
            let mut b_acc = 0.0_f64;
            for i in 0..n_eff {
                b_acc += v_cols[r][i] * u_resid[i];
            }
            b_po[r] = b_acc / nf;
        }
        let j_po_inv = invert_jacobian(j_po.as_ref(), "DmlPlpr")?;
        let mut theta = vec![0.0_f64; p_d];
        for r in 0..p_d {
            let mut acc = 0.0_f64;
            for c in 0..p_d {
                acc += -j_po_inv[(r, c)] * b_po[c];
            }
            theta[r] = acc;
        }

        let (jacobian, j_inv, psi_eff) = match config.score {
            PlrScore::PartiallingOut => {
                let mut psi_eff = vec![vec![0.0_f64; n_eff]; p_d];
                for i in 0..n_eff {
                    let mut v_dot_theta = 0.0_f64;
                    for c in 0..p_d {
                        v_dot_theta += v_cols[c][i] * theta[c];
                    }
                    let resid = u_resid[i] - v_dot_theta;
                    for r in 0..p_d {
                        psi_eff[r][i] = v_cols[r][i] * resid;
                    }
                }
                (j_po, j_po_inv, psi_eff)
            }
            PlrScore::IvType => {
                let y_minus_dtheta: Vec<f64> = (0..n_eff)
                    .map(|i| {
                        let mut dt = 0.0_f64;
                        for c in 0..p_d {
                            dt += d_tilde_cols[c][i] * theta[c];
                        }
                        y_tilde[i] - dt
                    })
                    .collect();
                let g_hat = cross_fit_regressor(
                    x_l_mat.as_ref(),
                    &y_minus_dtheta,
                    &folds,
                    ml_l,
                    config.seed.wrapping_add(50),
                )?;
                let mut j_iv = Mat::<f64>::zeros(p_d, p_d);
                let mut b_iv = vec![0.0_f64; p_d];
                for r in 0..p_d {
                    for c in 0..p_d {
                        let mut acc = 0.0_f64;
                        for i in 0..n_eff {
                            acc += -v_cols[r][i] * d_tilde_cols[c][i];
                        }
                        j_iv[(r, c)] = acc / nf;
                    }
                    let mut b_acc = 0.0_f64;
                    for i in 0..n_eff {
                        b_acc += v_cols[r][i] * (y_tilde[i] - g_hat[i]);
                    }
                    b_iv[r] = b_acc / nf;
                }
                let j_iv_inv = invert_jacobian(j_iv.as_ref(), "DmlPlpr IvType")?;
                for r in 0..p_d {
                    let mut acc = 0.0_f64;
                    for c in 0..p_d {
                        acc += -j_iv_inv[(r, c)] * b_iv[c];
                    }
                    theta[r] = acc;
                }
                let mut psi_eff = vec![vec![0.0_f64; n_eff]; p_d];
                for i in 0..n_eff {
                    let mut d_dot_theta = 0.0_f64;
                    for c in 0..p_d {
                        d_dot_theta += d_tilde_cols[c][i] * theta[c];
                    }
                    let resid = y_tilde[i] - g_hat[i] - d_dot_theta;
                    for r in 0..p_d {
                        psi_eff[r][i] = v_cols[r][i] * resid;
                    }
                }
                (j_iv, j_iv_inv, psi_eff)
            }
        };

        let c_eff = contributions_from_psi(&psi_eff, j_inv.as_ref());
        // Zero-fill back to full original panel row alignment (`n_raw`).
        let mut psi_full = vec![vec![0.0_f64; n_raw]; p_d];
        let mut c_full = vec![vec![0.0_f64; n_raw]; p_d];
        for (loc, &orig) in active_orig_idx.iter().enumerate() {
            for k in 0..p_d {
                psi_full[k][orig] = psi_eff[k][loc];
                c_full[k][orig] = c_eff[k][loc];
            }
        }

        let labels: Vec<String> = if p_d == 1 {
            vec!["theta".to_owned()]
        } else {
            (0..p_d).map(|k| format!("theta[{k}]")).collect()
        };

        assemble_dml_ext_result(
            "dml_plpr",
            labels,
            theta,
            psi_full,
            jacobian,
            c_full,
            Some(unit_ids),
            n_eff,
            config.alpha,
        )
    }
}

// ============================================================================
// 3. DmlPq, DmlLpq, DmlCvar, DmlQte — Distributional & Quantile DML
// ============================================================================

/// Configuration for [`DmlPq`], [`DmlLpq`], and [`DmlCvar`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlQuantileConfig {
    /// Target quantile level $\tau \in (0, 1)$ (default `0.5`).
    pub quantile: f64,
    /// Target binary treatment arm (`0` or `1`, default `1`).
    pub treatment_level: usize,
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Propensity score post-processing config (default `normalize_ipw = true`, `clip = 0.01`).
    pub propensity: PropensityConfig,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster IDs (length $n$).
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlQuantileConfig {
    fn default() -> Self {
        Self {
            quantile: 0.5,
            treatment_level: 1,
            n_folds: 5,
            propensity: PropensityConfig {
                normalize_ipw: true,
                ..PropensityConfig::default()
            },
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlQuantileConfig {
    /// Create a fluent [`DmlQuantileConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQuantileConfigBuilder {
        DmlQuantileConfigBuilder::default()
    }

    fn validate(&self, context: &str, n: usize) -> SoResult<()> {
        if !self.quantile.is_finite() || self.quantile <= 0.0 || self.quantile >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "{context}: quantile must lie strictly in (0, 1), got {}",
                self.quantile
            )));
        }
        if self.treatment_level > 1 {
            return Err(SoError::InvalidInput(format!(
                "{context}: treatment_level must be 0 or 1, got {}",
                self.treatment_level
            )));
        }
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "{context}: n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        self.propensity.validate()?;
        validate_alpha(context, self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len(&format!("{context} clusters"), cl.len(), n)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlQuantileConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlQuantileConfigBuilder {
    config: DmlQuantileConfig,
}

impl DmlQuantileConfigBuilder {
    /// Set target quantile level $\tau \in (0, 1)$.
    #[must_use]
    pub fn with_quantile(mut self, quantile: f64) -> Self {
        self.config.quantile = quantile;
        self
    }

    /// Set binary treatment level (`0` or `1`).
    #[must_use]
    pub fn with_treatment_level(mut self, treatment_level: usize) -> Self {
        self.config.treatment_level = treatment_level;
        self
    }

    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set propensity post-processing configuration.
    #[must_use]
    pub fn with_propensity(mut self, propensity: PropensityConfig) -> Self {
        self.config.propensity = propensity;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set optional cluster identifiers.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Vec<usize>>) -> Self {
        self.config.clusters = clusters;
        self
    }
}

impl ConfigBuilder for DmlQuantileConfigBuilder {
    type Config = DmlQuantileConfig;

    fn build(self) -> SoResult<Self::Config> {
        if !self.config.quantile.is_finite()
            || self.config.quantile <= 0.0
            || self.config.quantile >= 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "DmlQuantileConfig::quantile must lie strictly in (0, 1), got {}",
                self.config.quantile
            )));
        }
        if self.config.treatment_level > 1 {
            return Err(SoError::InvalidInput(format!(
                "DmlQuantileConfig::treatment_level must be 0 or 1, got {}",
                self.config.treatment_level
            )));
        }
        if self.config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlQuantileConfig::n_folds must be >= 2, got {}",
                self.config.n_folds
            )));
        }
        self.config.propensity.validate()?;
        validate_alpha("DmlQuantileConfig", self.config.alpha)?;
        Ok(self.config)
    }
}

/// Weighted Silverman Gaussian KDE density estimate $\hat{f}_{Y(d)}(\hat{\theta})$ matching
/// `statsmodels.nonparametric.KDEUnivariate` bandwidth rule, failing closed on constant $Y$,
/// non-positive weight sum ($\sum w_i \le 10^{-12}$), or vanishing density ($\hat{J} \le 10^{-12}$).
fn silverman_kde_jacobian(y: &[f64], theta: f64, weights: &[f64], context: &str) -> SoResult<f64> {
    let n = y.len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("{context} KDE Jacobian"),
            required: 2,
            actual: n,
        });
    }
    let nf = n as f64;
    let u: Vec<f64> = y.iter().map(|&yi| yi - theta).collect();
    let mean_u = u.iter().sum::<f64>() / nf;
    let var_u = u
        .iter()
        .map(|&ui| {
            let d = ui - mean_u;
            d * d
        })
        .sum::<f64>()
        / ((n - 1) as f64);
    let s_u = var_u.max(0.0).sqrt();
    if !s_u.is_finite() || s_u <= 1e-15 {
        return Err(SoError::NumericalInstability(format!(
            "{context}: outcome Y is constant or near-constant (sd={s_u:.3e}); quantile Jacobian undefined"
        )));
    }
    let iqr_u = empirical_quantile(&u, 0.75) - empirical_quantile(&u, 0.25);
    let scale_a = if iqr_u > 0.0 {
        s_u.min(iqr_u / 1.349)
    } else {
        s_u
    };
    let h = 0.9 * scale_a * nf.powf(-0.2);
    if !h.is_finite() || h <= 1e-15 {
        return Err(SoError::NumericalInstability(format!(
            "{context}: Silverman KDE bandwidth collapsed (h={h:.3e})"
        )));
    }
    let w_sum: f64 = weights.iter().sum();
    if !w_sum.is_finite() || w_sum <= 1e-12 {
        return Err(SoError::NumericalInstability(format!(
            "{context}: signed KDE weight sum ({w_sum:.3e}) <= 1e-12; quantile Jacobian unstable"
        )));
    }
    let inv_2h2 = 0.5 / (h * h);
    let mut k_sum = 0.0_f64;
    for (&yi, &wi) in y.iter().zip(weights.iter()) {
        let diff = yi - theta;
        k_sum += wi * (-diff * diff * inv_2h2).exp();
    }
    let j_hat = k_sum / (h * (2.0 * PI).sqrt() * w_sum);
    if !j_hat.is_finite() || j_hat <= 1e-12 {
        return Err(SoError::NumericalInstability(format!(
            "{context}: estimated quantile density Jacobian ({j_hat:.3e}) <= 1e-12"
        )));
    }
    Ok(j_hat)
}

/// Solve a step-function quantile moment $\frac{1}{n}\sum_i a_i \mathbf{1}\{Y_i \le \theta\} + c = 0$
/// accurately over $[y_{\min}, y_{\max}]$ without flat-plateau stagnation, refining via Brent when
/// bracketed across a jump.
fn solve_step_quantile_score(y: &[f64], jump_weights: &[f64], base_offset: f64) -> SoResult<f64> {
    let n = y.len();
    if n == 0 {
        return Err(SoError::InsufficientObservations {
            context: "solve_step_quantile_score".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let nf = n as f64;
    let mut pairs: Vec<(f64, f64)> = y
        .iter()
        .copied()
        .zip(jump_weights.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let y_min = pairs[0].0;
    let y_max = pairs[n - 1].0;
    if (y_max - y_min).abs() <= 1e-15 {
        return Ok(y_min);
    }

    let mut best_theta = y_min;
    let mut best_abs = f64::INFINITY;
    let mut cum = 0.0_f64;
    let mut prev_val = base_offset;
    let mut cross_bracket: Option<(f64, f64)> = None;

    let mut i = 0usize;
    while i < n {
        let cur_y = pairs[i].0;
        let prev_y = if i == 0 {
            cur_y - 1e-9 * cur_y.abs().max(1.0)
        } else {
            pairs[i - 1].0
        };
        while i < n && pairs[i].0 == cur_y {
            cum += pairs[i].1;
            i += 1;
        }
        let val = base_offset + cum / nf;
        if val.abs() < best_abs {
            best_abs = val.abs();
            best_theta = cur_y;
        }
        if cross_bracket.is_none() && prev_val * val <= 0.0 && prev_y < cur_y {
            cross_bracket = Some((prev_y, cur_y));
        }
        prev_val = val;
    }

    let eval_abs = |theta: f64| -> SoResult<f64> {
        let mut s = 0.0_f64;
        for (&yi, &wi) in y.iter().zip(jump_weights.iter()) {
            if yi <= theta {
                s += wi;
            }
        }
        Ok((base_offset + s / nf).abs())
    };

    if let Some((a, b)) = cross_bracket {
        let eval_signed = |theta: f64| -> SoResult<f64> {
            let mut s = 0.0_f64;
            for (&yi, &wi) in y.iter().zip(jump_weights.iter()) {
                if yi <= theta {
                    s += wi;
                }
            }
            Ok(base_offset + s / nf)
        };
        if let Ok(root) = brent_root_try(eval_signed, a, b, 1e-10, 100) {
            let r_abs = eval_abs(root)?;
            if r_abs <= best_abs {
                return Ok(root);
            }
        }
    }

    let span = y_max - y_min;
    if let Ok((brent_x, brent_val)) = brent_min_try(
        eval_abs,
        y_min - 1e-6 * span,
        y_max + 1e-6 * span,
        1e-10,
        100,
    ) && brent_val < best_abs
    {
        return Ok(brent_x);
    }

    Ok(best_theta)
}

/// Stratified 50/50 split of `indices` preserving binary/discrete strata.
fn split_half_stratified(
    indices: &[usize],
    strata: &[i32],
    rng: &mut SoRng,
) -> (Vec<usize>, Vec<usize>) {
    let mut by_stratum: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &idx in indices {
        by_stratum.entry(strata[idx]).or_default().push(idx);
    }
    let mut part1 = Vec::with_capacity(indices.len() / 2 + 1);
    let mut part2 = Vec::with_capacity(indices.len() / 2 + 1);
    for (_, mut grp) in by_stratum {
        rng.shuffle(&mut grp);
        let half = grp.len() / 2;
        part1.extend_from_slice(&grp[..half]);
        part2.extend_from_slice(&grp[half..]);
    }
    part1.sort_unstable();
    part2.sort_unstable();
    (part1, part2)
}

/// Internal potential-quantile fit accepting prebuilt folds so [`DmlQte`] synchronizes across arms/quantiles.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal synchronized PQ core shared by DmlPq and DmlQte"
)]
fn fit_pq_with_folds(
    y: &[f64],
    d: &[f64],
    x: MatRef<'_, f64>,
    folds: &[Vec<usize>],
    ml_g: &dyn ClassifierFactory,
    ml_m: &dyn ClassifierFactory,
    config: &DmlQuantileConfig,
    seed_offset: u64,
) -> SoResult<DmlExtResult> {
    let n = y.len();
    let tau = config.quantile;
    let arm = config.treatment_level;
    let d_strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
    let is_arm = |di: f64| -> bool { if arm == 1 { di >= 0.5 } else { di < 0.5 } };

    let mut g_hat = vec![0.0_f64; n];
    let mut m_raw = vec![0.0_f64; n];
    let fold_streams =
        SoRng::seed(config.seed.wrapping_add(seed_offset)).split_streams(folds.len());

    for (val_rows, mut fold_rng) in folds.iter().zip(fold_streams) {
        let mut is_val = vec![false; n];
        for &idx in val_rows {
            is_val[idx] = true;
        }
        let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
        let (tr1, tr2) = split_half_stratified(&train_rows, &d_strata, &mut fold_rng);
        if tr1.len() < 4 || tr2.len() < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlPq 50/50 split of outer training fold".to_owned(),
                required: 4,
                actual: tr1.len().min(tr2.len()),
            });
        }

        // Preliminary IPW quantile on tr1.
        let x1 = subset_mat(x, &tr1);
        let d1 = subset_slice(d, &tr1);
        let y1 = subset_slice(y, &tr1);
        let s1: Vec<i32> = d1.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let k_sub = 3.min(tr1.len() / 2).max(2);
        let sub_folds = build_folds(tr1.len(), k_sub, Some(&s1), None, &mut fold_rng)?;
        let m1_raw = cross_fit_classifier(
            x1.as_ref(),
            &d1,
            &sub_folds,
            ml_m,
            config.propensity.clip,
            fold_rng.seed_value().wrapping_add(1),
        )?;
        let m1_proc =
            PropensityProcessor::process(&m1_raw, &d1, Some(&sub_folds), &config.propensity)?;
        let ipw1: Vec<f64> = (0..tr1.len())
            .map(|i| {
                if is_arm(d1[i]) {
                    let pd = if arm == 1 {
                        m1_proc.processed[i]
                    } else {
                        1.0 - m1_proc.processed[i]
                    };
                    1.0 / pd.max(1e-12)
                } else {
                    0.0
                }
            })
            .collect();
        let theta_ipw_k = solve_step_quantile_score(&y1, &ipw1, -tau)?;

        // Fit binary outcome classifier ml_g on {i in tr2 : D_i == arm} for 1{Y_i <= theta_ipw_k}.
        let tr2_arm: Vec<usize> = tr2.iter().copied().filter(|&i| is_arm(d[i])).collect();
        if tr2_arm.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlPq ml_g arm subset".to_owned(),
                required: 2,
                actual: tr2_arm.len(),
            });
        }
        let y2_ind: Vec<f64> = tr2_arm
            .iter()
            .map(|&i| if y[i] <= theta_ipw_k { 1.0 } else { 0.0 })
            .collect();
        let n_pos = y2_ind.iter().filter(|&&v| v >= 0.5).count();
        let x_val = subset_mat(x, val_rows);
        if n_pos == 0 || n_pos == y2_ind.len() {
            let cp = ((n_pos as f64) / (y2_ind.len() as f64)).clamp(1e-6, 1.0 - 1e-6);
            for &idx in val_rows {
                g_hat[idx] = cp;
            }
        } else {
            let x2_arm = subset_mat(x, &tr2_arm);
            let g_fit = ml_g.fit(
                x2_arm.as_ref(),
                &y2_ind,
                None,
                fold_rng.seed_value().wrapping_add(2),
            )?;
            let g_preds = g_fit.predict_proba(x_val.as_ref())?;
            for (&idx, gp) in val_rows.iter().zip(g_preds) {
                g_hat[idx] = gp.clamp(0.0, 1.0);
            }
        }

        // Fit propensity classifier ml_m on full outer training fold.
        let x_tr = subset_mat(x, &train_rows);
        let d_tr = subset_slice(d, &train_rows);
        let m_fit = ml_m.fit(
            x_tr.as_ref(),
            &d_tr,
            None,
            fold_rng.seed_value().wrapping_add(3),
        )?;
        let m_preds = m_fit.predict_proba(x_val.as_ref())?;
        for (&idx, mp) in val_rows.iter().zip(m_preds) {
            m_raw[idx] = mp.clamp(1e-12, 1.0 - 1e-12);
        }
    }

    let prop_res = PropensityProcessor::process(&m_raw, d, Some(folds), &config.propensity)?;
    let w_arm: Vec<f64> = (0..n)
        .map(|i| {
            if is_arm(d[i]) {
                let pd = if arm == 1 {
                    prop_res.processed[i]
                } else {
                    1.0 - prop_res.processed[i]
                };
                1.0 / pd.max(1e-12)
            } else {
                0.0
            }
        })
        .collect();

    let nf = n as f64;
    let base_offset = (0..n)
        .map(|i| g_hat[i] * (1.0 - w_arm[i]) - tau)
        .sum::<f64>()
        / nf;
    let theta_hat = solve_step_quantile_score(y, &w_arm, base_offset)?;
    let j_hat = silverman_kde_jacobian(y, theta_hat, &w_arm, "DmlPq")?;

    let psi_vec: Vec<f64> = (0..n)
        .map(|i| {
            let ind_y = if y[i] <= theta_hat { 1.0 } else { 0.0 };
            w_arm[i] * (ind_y - g_hat[i]) + g_hat[i] - tau
        })
        .collect();
    let jacobian = Mat::from_fn(1, 1, |_, _| j_hat);
    let j_inv = Mat::from_fn(1, 1, |_, _| 1.0 / j_hat);
    let psi = vec![psi_vec];
    let contribs = contributions_from_psi(&psi, j_inv.as_ref());

    assemble_dml_ext_result(
        "dml_pq",
        vec![format!("pq(d={arm},tau={tau:.3})")],
        vec![theta_hat],
        psi,
        jacobian,
        contribs,
        config.clusters.as_deref(),
        n,
        config.alpha,
    )
}

/// Potential Quantile DoubleML estimator (`DoubleMLPQ`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlPq;

impl DmlPq {
    /// Create a fluent [`DmlQuantileConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQuantileConfigBuilder {
        DmlQuantileConfigBuilder::default()
    }

    /// Fit [`DmlPq`] for potential outcome quantile $Q_\tau(Y(d))$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, insufficient arm observations, or singular KDE Jacobian.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn ClassifierFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlQuantileConfig,
    ) -> SoResult<DmlExtResult> {
        let (n, _) = validate_x_and_y("DmlPq::fit", x, y)?;
        validate_binary_slice("DmlPq::fit d", d)?;
        validate_vec_len("DmlPq::fit d", d.len(), n)?;
        config.validate("DmlPq::fit", n)?;
        let d_strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&d_strata),
            config.clusters.as_deref(),
            &mut rng,
        )?;
        fit_pq_with_folds(y, d, x, &folds, ml_g, ml_m, config, 100)
    }
}

/// Internal LPQ fit accepting prebuilt folds so [`DmlQte`] synchronizes across arms/quantiles.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal synchronized LPQ core shared by DmlLpq and DmlQte"
)]
fn fit_lpq_with_folds(
    y: &[f64],
    d: &[f64],
    z: &[f64],
    x: MatRef<'_, f64>,
    folds: &[Vec<usize>],
    ml_g: &dyn ClassifierFactory,
    ml_m_z: &dyn ClassifierFactory,
    ml_m_d: &dyn ClassifierFactory,
    config: &DmlQuantileConfig,
    seed_offset: u64,
) -> SoResult<DmlExtResult> {
    let n = y.len();
    let tau = config.quantile;
    let arm = config.treatment_level;
    let s_d = if arm == 1 { 1.0 } else { -1.0 };
    let is_arm = |di: f64| -> bool { if arm == 1 { di >= 0.5 } else { di < 0.5 } };
    let dz_strata: Vec<i32> = (0..n)
        .map(|i| i32::from(d[i] >= 0.5) + 2 * i32::from(z[i] >= 0.5))
        .collect();

    let mut g_du0 = vec![0.0_f64; n];
    let mut g_du1 = vec![0.0_f64; n];
    let mut m_z_raw = vec![0.0_f64; n];
    let mut m_d0 = vec![0.0_f64; n];
    let mut m_d1 = vec![0.0_f64; n];

    let fold_streams =
        SoRng::seed(config.seed.wrapping_add(seed_offset)).split_streams(folds.len());

    for (val_rows, mut fold_rng) in folds.iter().zip(fold_streams) {
        let mut is_val = vec![false; n];
        for &idx in val_rows {
            is_val[idx] = true;
        }
        let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
        let (tr1, tr2) = split_half_stratified(&train_rows, &dz_strata, &mut fold_rng);
        if tr1.len() < 4 || tr2.len() < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlLpq 50/50 split of outer training fold".to_owned(),
                required: 4,
                actual: tr1.len().min(tr2.len()),
            });
        }

        // Preliminary theta_ipw on tr1 using instrument-weighted local quantile score.
        let x1 = subset_mat(x, &tr1);
        let d1 = subset_slice(d, &tr1);
        let z1 = subset_slice(z, &tr1);
        let y1 = subset_slice(y, &tr1);
        let s1: Vec<i32> = z1.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let k_sub = 3.min(tr1.len() / 2).max(2);
        let sub_folds = build_folds(tr1.len(), k_sub, Some(&s1), None, &mut fold_rng)?;
        let mz1_raw = cross_fit_classifier(
            x1.as_ref(),
            &z1,
            &sub_folds,
            ml_m_z,
            config.propensity.clip,
            fold_rng.seed_value().wrapping_add(1),
        )?;
        let mz1_proc =
            PropensityProcessor::process(&mz1_raw, &z1, Some(&sub_folds), &config.propensity)?;
        let mut pi1 = 0.0_f64;
        for i in 0..tr1.len() {
            let pzi = mz1_proc.processed[i].clamp(1e-12, 1.0 - 1e-12);
            let w_iv = if z1[i] >= 0.5 {
                1.0 / pzi
            } else {
                -1.0 / (1.0 - pzi)
            };
            pi1 += w_iv * d1[i];
        }
        pi1 /= tr1.len() as f64;
        let theta_ipw_k = if pi1.abs() > 1e-8 {
            let jw1: Vec<f64> = (0..tr1.len())
                .map(|i| {
                    if is_arm(d1[i]) {
                        let pzi = mz1_proc.processed[i].clamp(1e-12, 1.0 - 1e-12);
                        let w_iv = if z1[i] >= 0.5 {
                            1.0 / pzi
                        } else {
                            -1.0 / (1.0 - pzi)
                        };
                        (s_d / pi1) * w_iv
                    } else {
                        0.0
                    }
                })
                .collect();
            solve_step_quantile_score(&y1, &jw1, -tau)?
        } else {
            empirical_quantile(&y1, tau)
        };

        let x_val = subset_mat(x, val_rows);
        // Fit g_{du|0}, g_{du|1} on tr2 split by Z=0 / Z=1.
        for (z_val, target_out, seed_add) in [(0, &mut g_du0, 2u64), (1, &mut g_du1, 3u64)] {
            let tr2_z: Vec<usize> = tr2
                .iter()
                .copied()
                .filter(|&i| if z_val == 1 { z[i] >= 0.5 } else { z[i] < 0.5 })
                .collect();
            if tr2_z.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("DmlLpq g_du|Z={z_val} training subset"),
                    required: 2,
                    actual: tr2_z.len(),
                });
            }
            let y2_ind: Vec<f64> = tr2_z
                .iter()
                .map(|&i| {
                    if is_arm(d[i]) && y[i] <= theta_ipw_k {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let n_pos = y2_ind.iter().filter(|&&v| v >= 0.5).count();
            if n_pos == 0 || n_pos == y2_ind.len() {
                let cp = ((n_pos as f64) / (y2_ind.len() as f64)).clamp(1e-6, 1.0 - 1e-6);
                for &idx in val_rows {
                    target_out[idx] = cp;
                }
            } else {
                let x2_z = subset_mat(x, &tr2_z);
                let g_fit = ml_g.fit(
                    x2_z.as_ref(),
                    &y2_ind,
                    None,
                    fold_rng.seed_value().wrapping_add(seed_add),
                )?;
                let preds = g_fit.predict_proba(x_val.as_ref())?;
                for (&idx, gp) in val_rows.iter().zip(preds) {
                    target_out[idx] = gp.clamp(0.0, 1.0);
                }
            }
        }

        // Fit m_Z, m_{D|0}, m_{D|1} on full outer training fold.
        let x_tr = subset_mat(x, &train_rows);
        let z_tr = subset_slice(z, &train_rows);
        let mz_fit = ml_m_z.fit(
            x_tr.as_ref(),
            &z_tr,
            None,
            fold_rng.seed_value().wrapping_add(4),
        )?;
        let mz_preds = mz_fit.predict_proba(x_val.as_ref())?;
        for (&idx, mp) in val_rows.iter().zip(mz_preds) {
            m_z_raw[idx] = mp.clamp(1e-12, 1.0 - 1e-12);
        }

        for (z_val, target_out, seed_add) in [(0, &mut m_d0, 5u64), (1, &mut m_d1, 6u64)] {
            let tr_z: Vec<usize> = train_rows
                .iter()
                .copied()
                .filter(|&i| if z_val == 1 { z[i] >= 0.5 } else { z[i] < 0.5 })
                .collect();
            if tr_z.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("DmlLpq m_D|Z={z_val} training subset"),
                    required: 2,
                    actual: tr_z.len(),
                });
            }
            let d_z = subset_slice(d, &tr_z);
            let n_pos = d_z.iter().filter(|&&v| v >= 0.5).count();
            if n_pos == 0 || n_pos == d_z.len() {
                let cp = ((n_pos as f64) / (d_z.len() as f64)).clamp(1e-6, 1.0 - 1e-6);
                for &idx in val_rows {
                    target_out[idx] = cp;
                }
            } else {
                let x_z = subset_mat(x, &tr_z);
                let md_fit = ml_m_d.fit(
                    x_z.as_ref(),
                    &d_z,
                    None,
                    fold_rng.seed_value().wrapping_add(seed_add),
                )?;
                let preds = md_fit.predict_proba(x_val.as_ref())?;
                for (&idx, mp) in val_rows.iter().zip(preds) {
                    target_out[idx] = mp.clamp(0.0, 1.0);
                }
            }
        }
    }

    let prop_z = PropensityProcessor::process(&m_z_raw, z, Some(folds), &config.propensity)?;
    let nf = n as f64;
    let mut pi_comp = 0.0_f64;
    for i in 0..n {
        let mz = prop_z.processed[i].clamp(1e-12, 1.0 - 1e-12);
        pi_comp += m_d1[i] - m_d0[i] + (z[i] / mz) * (d[i] - m_d1[i])
            - ((1.0 - z[i]) / (1.0 - mz)) * (d[i] - m_d0[i]);
    }
    pi_comp /= nf;
    if !pi_comp.is_finite() || pi_comp.abs() <= 1e-12 {
        return Err(SoError::SingularMatrix(format!(
            "DmlLpq: estimated complier share ({pi_comp:.3e}) is near zero (weak/invalid instrument)"
        )));
    }

    let mut jump_weights = Vec::with_capacity(n);
    let mut base_sum = 0.0_f64;
    for i in 0..n {
        let mz = prop_z.processed[i].clamp(1e-12, 1.0 - 1e-12);
        let z_term = z[i] / mz - (1.0 - z[i]) / (1.0 - mz);
        let ind_d = if is_arm(d[i]) { 1.0 } else { 0.0 };
        jump_weights.push((s_d / pi_comp) * z_term * ind_d);
        let g_part =
            g_du1[i] - g_du0[i] - (z[i] / mz) * g_du1[i] + ((1.0 - z[i]) / (1.0 - mz)) * g_du0[i];
        base_sum += (s_d / pi_comp) * g_part - tau;
    }
    let base_offset = base_sum / nf;
    let theta_hat = solve_step_quantile_score(y, &jump_weights, base_offset)?;
    let j_hat = silverman_kde_jacobian(y, theta_hat, &jump_weights, "DmlLpq")?;

    let psi_vec: Vec<f64> = (0..n)
        .map(|i| {
            let mz = prop_z.processed[i].clamp(1e-12, 1.0 - 1e-12);
            let ind_dy = if is_arm(d[i]) && y[i] <= theta_hat {
                1.0
            } else {
                0.0
            };
            (s_d / pi_comp)
                * (g_du1[i] - g_du0[i] + (z[i] / mz) * (ind_dy - g_du1[i])
                    - ((1.0 - z[i]) / (1.0 - mz)) * (ind_dy - g_du0[i]))
                - tau
        })
        .collect();
    let jacobian = Mat::from_fn(1, 1, |_, _| j_hat);
    let j_inv = Mat::from_fn(1, 1, |_, _| 1.0 / j_hat);
    let psi = vec![psi_vec];
    let contribs = contributions_from_psi(&psi, j_inv.as_ref());

    assemble_dml_ext_result(
        "dml_lpq",
        vec![format!("lpq(d={arm},tau={tau:.3})")],
        vec![theta_hat],
        psi,
        jacobian,
        contribs,
        config.clusters.as_deref(),
        n,
        config.alpha,
    )
}

/// Local Potential Quantile (IV) DoubleML estimator (`DoubleMLLPQ`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlLpq;

impl DmlLpq {
    /// Create a fluent [`DmlQuantileConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQuantileConfigBuilder {
        DmlQuantileConfigBuilder::default()
    }

    /// Fit [`DmlLpq`] for complier potential outcome quantile under binary instrument $Z \in \{0, 1\}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, weak instrument, non-positive signed KDE weight sum,
    /// constant $Y$, or vanishing KDE Jacobian.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical DoubleML LPQ signature requiring y, d, z, x, three classifiers, and config"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        z: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn ClassifierFactory,
        ml_m_z: &dyn ClassifierFactory,
        ml_m_d: &dyn ClassifierFactory,
        config: &DmlQuantileConfig,
    ) -> SoResult<DmlExtResult> {
        let (n, _) = validate_x_and_y("DmlLpq::fit", x, y)?;
        validate_binary_slice("DmlLpq::fit d", d)?;
        validate_binary_slice("DmlLpq::fit z", z)?;
        validate_vec_len("DmlLpq::fit d", d.len(), n)?;
        validate_vec_len("DmlLpq::fit z", z.len(), n)?;
        config.validate("DmlLpq::fit", n)?;
        let dz_strata: Vec<i32> = (0..n)
            .map(|i| i32::from(d[i] >= 0.5) + 2 * i32::from(z[i] >= 0.5))
            .collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&dz_strata),
            config.clusters.as_deref(),
            &mut rng,
        )?;
        fit_lpq_with_folds(y, d, z, x, &folds, ml_g, ml_m_z, ml_m_d, config, 200)
    }
}

/// Internal CVaR fit accepting prebuilt folds so [`DmlQte`] synchronizes across arms/quantiles.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal synchronized CVaR core shared by DmlCvar and DmlQte"
)]
fn fit_cvar_with_folds(
    y: &[f64],
    d: &[f64],
    x: MatRef<'_, f64>,
    folds: &[Vec<usize>],
    ml_g: &dyn RegressorFactory,
    ml_m: &dyn ClassifierFactory,
    config: &DmlQuantileConfig,
    seed_offset: u64,
) -> SoResult<DmlExtResult> {
    let n = y.len();
    let tau = config.quantile;
    let arm = config.treatment_level;
    let d_strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
    let is_arm = |di: f64| -> bool { if arm == 1 { di >= 0.5 } else { di < 0.5 } };

    let mut g_hat = vec![0.0_f64; n];
    let mut m_raw = vec![0.0_f64; n];
    let mut q_folds = Vec::with_capacity(folds.len());
    let fold_streams =
        SoRng::seed(config.seed.wrapping_add(seed_offset)).split_streams(folds.len());

    for (val_rows, mut fold_rng) in folds.iter().zip(fold_streams) {
        let mut is_val = vec![false; n];
        for &idx in val_rows {
            is_val[idx] = true;
        }
        let train_rows: Vec<usize> = (0..n).filter(|&i| !is_val[i]).collect();
        let (tr1, tr2) = split_half_stratified(&train_rows, &d_strata, &mut fold_rng);
        if tr1.len() < 4 || tr2.len() < 4 {
            return Err(SoError::InsufficientObservations {
                context: "DmlCvar 50/50 split of outer training fold".to_owned(),
                required: 4,
                actual: tr1.len().min(tr2.len()),
            });
        }

        let x1 = subset_mat(x, &tr1);
        let d1 = subset_slice(d, &tr1);
        let y1 = subset_slice(y, &tr1);
        let s1: Vec<i32> = d1.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let k_sub = 3.min(tr1.len() / 2).max(2);
        let sub_folds = build_folds(tr1.len(), k_sub, Some(&s1), None, &mut fold_rng)?;
        let m1_raw = cross_fit_classifier(
            x1.as_ref(),
            &d1,
            &sub_folds,
            ml_m,
            config.propensity.clip,
            fold_rng.seed_value().wrapping_add(1),
        )?;
        let m1_proc =
            PropensityProcessor::process(&m1_raw, &d1, Some(&sub_folds), &config.propensity)?;
        let ipw1: Vec<f64> = (0..tr1.len())
            .map(|i| {
                if is_arm(d1[i]) {
                    let pd = if arm == 1 {
                        m1_proc.processed[i]
                    } else {
                        1.0 - m1_proc.processed[i]
                    };
                    1.0 / pd.max(1e-12)
                } else {
                    0.0
                }
            })
            .collect();
        let q_k = solve_step_quantile_score(&y1, &ipw1, -tau)?;
        q_folds.push(q_k);

        let tr2_arm: Vec<usize> = tr2.iter().copied().filter(|&i| is_arm(d[i])).collect();
        if tr2_arm.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlCvar ml_g arm subset".to_owned(),
                required: 2,
                actual: tr2_arm.len(),
            });
        }
        let r_tr2: Vec<f64> = tr2_arm
            .iter()
            .map(|&i| q_k.max((y[i] - tau * q_k) / (1.0 - tau)))
            .collect();
        let x2_arm = subset_mat(x, &tr2_arm);
        let x_val = subset_mat(x, val_rows);
        let g_fit = ml_g.fit(
            x2_arm.as_ref(),
            &r_tr2,
            None,
            fold_rng.seed_value().wrapping_add(2),
        )?;
        let g_preds = g_fit.predict(x_val.as_ref())?;
        for (&idx, gp) in val_rows.iter().zip(g_preds) {
            g_hat[idx] = gp;
        }

        let x_tr = subset_mat(x, &train_rows);
        let d_tr = subset_slice(d, &train_rows);
        let m_fit = ml_m.fit(
            x_tr.as_ref(),
            &d_tr,
            None,
            fold_rng.seed_value().wrapping_add(3),
        )?;
        let m_preds = m_fit.predict_proba(x_val.as_ref())?;
        for (&idx, mp) in val_rows.iter().zip(m_preds) {
            m_raw[idx] = mp.clamp(1e-12, 1.0 - 1e-12);
        }
    }

    let prop_res = PropensityProcessor::process(&m_raw, d, Some(folds), &config.propensity)?;
    let q_bar = q_folds.iter().sum::<f64>() / (q_folds.len() as f64);
    let nf = n as f64;
    let psi_b: Vec<f64> = (0..n)
        .map(|i| {
            let r_i = q_bar.max((y[i] - tau * q_bar) / (1.0 - tau));
            if is_arm(d[i]) {
                let pd = if arm == 1 {
                    prop_res.processed[i]
                } else {
                    1.0 - prop_res.processed[i]
                };
                (r_i - g_hat[i]) / pd.max(1e-12) + g_hat[i]
            } else {
                g_hat[i]
            }
        })
        .collect();
    let theta_hat = psi_b.iter().sum::<f64>() / nf;
    let psi_vec: Vec<f64> = psi_b.iter().map(|&b| b - theta_hat).collect();
    let jacobian = Mat::from_fn(1, 1, |_, _| -1.0);
    let j_inv = Mat::from_fn(1, 1, |_, _| -1.0);
    let psi = vec![psi_vec];
    let contribs = contributions_from_psi(&psi, j_inv.as_ref());

    assemble_dml_ext_result(
        "dml_cvar",
        vec![format!("cvar(d={arm},tau={tau:.3})")],
        vec![theta_hat],
        psi,
        jacobian,
        contribs,
        config.clusters.as_deref(),
        n,
        config.alpha,
    )
}

/// Conditional Value-at-Risk DoubleML estimator (`DoubleMLCVAR`, Rockafellar–Uryasev linear score).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlCvar;

impl DmlCvar {
    /// Create a fluent [`DmlQuantileConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQuantileConfigBuilder {
        DmlQuantileConfigBuilder::default()
    }

    /// Fit [`DmlCvar`] for potential outcome $\mathrm{CVaR}_\tau(Y(d)) = \mathbb{E}[Y(d) \mid Y(d) \ge Q_\tau(Y(d))]$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or insufficient arm observations.
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlQuantileConfig,
    ) -> SoResult<DmlExtResult> {
        let (n, _) = validate_x_and_y("DmlCvar::fit", x, y)?;
        validate_binary_slice("DmlCvar::fit d", d)?;
        validate_vec_len("DmlCvar::fit d", d.len(), n)?;
        config.validate("DmlCvar::fit", n)?;
        let d_strata: Vec<i32> = d.iter().map(|&v| i32::from(v >= 0.5)).collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&d_strata),
            config.clusters.as_deref(),
            &mut rng,
        )?;
        fit_cvar_with_folds(y, d, x, &folds, ml_g, ml_m, config, 300)
    }
}

/// Underlying potential-distributional estimator for [`DmlQte`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QteMethod {
    /// Potential Quantile Treatment Effect $Q_\tau(Y(1)) - Q_\tau(Y(0))$ (default).
    #[default]
    Pq,
    /// Local (complier IV) Quantile Treatment Effect $Q_\tau(Y(1)\mid C) - Q_\tau(Y(0)\mid C)$.
    Lpq,
    /// Conditional Value-at-Risk Treatment Effect $\mathrm{CVaR}_\tau(Y(1)) - \mathrm{CVaR}_\tau(Y(0))$.
    Cvar,
}

/// Configuration for [`DmlQte`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlQteConfig {
    /// Target quantile grid $(\tau_1, \dots, \tau_M)$ with each $\tau_m \in (0, 1)$.
    pub quantiles: Vec<f64>,
    /// Underlying method (`Pq`, `Lpq`, or `Cvar`).
    pub method: QteMethod,
    /// Number of synchronized cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Propensity post-processing configuration.
    pub propensity: PropensityConfig,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster IDs (length $n$).
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlQteConfig {
    fn default() -> Self {
        Self {
            quantiles: vec![0.25, 0.5, 0.75],
            method: QteMethod::Pq,
            n_folds: 5,
            propensity: PropensityConfig {
                normalize_ipw: true,
                ..PropensityConfig::default()
            },
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlQteConfig {
    /// Create a fluent [`DmlQteConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQteConfigBuilder {
        DmlQteConfigBuilder::default()
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        validate_non_empty("DmlQteConfig::quantiles", &self.quantiles)?;
        for &tau in &self.quantiles {
            if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "DmlQteConfig: every quantile must lie strictly in (0, 1), got {tau}"
                )));
            }
        }
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlQteConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        self.propensity.validate()?;
        validate_alpha("DmlQteConfig", self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len("DmlQteConfig clusters", cl.len(), n)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlQteConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlQteConfigBuilder {
    config: DmlQteConfig,
}

impl DmlQteConfigBuilder {
    /// Set target quantile vector.
    #[must_use]
    pub fn with_quantiles(mut self, quantiles: Vec<f64>) -> Self {
        self.config.quantiles = quantiles;
        self
    }

    /// Set distributional method (`Pq`, `Lpq`, or `Cvar`).
    #[must_use]
    pub fn with_method(mut self, method: QteMethod) -> Self {
        self.config.method = method;
        self
    }

    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set propensity post-processing configuration.
    #[must_use]
    pub fn with_propensity(mut self, propensity: PropensityConfig) -> Self {
        self.config.propensity = propensity;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set optional cluster identifiers.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Vec<usize>>) -> Self {
        self.config.clusters = clusters;
        self
    }
}

impl ConfigBuilder for DmlQteConfigBuilder {
    type Config = DmlQteConfig;

    fn build(self) -> SoResult<Self::Config> {
        validate_non_empty("DmlQteConfig::quantiles", &self.config.quantiles)?;
        for &tau in &self.config.quantiles {
            if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "DmlQteConfig: every quantile must lie strictly in (0, 1), got {tau}"
                )));
            }
        }
        if self.config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlQteConfig::n_folds must be >= 2, got {}",
                self.config.n_folds
            )));
        }
        self.config.propensity.validate()?;
        validate_alpha("DmlQteConfig", self.config.alpha)?;
        Ok(self.config)
    }
}

/// Synchronized Quantile / Local Quantile / CVaR Treatment Effect DoubleML estimator (`DoubleMLQTE`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlQte;

impl DmlQte {
    /// Create a fluent [`DmlQteConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlQteConfigBuilder {
        DmlQteConfigBuilder::default()
    }

    /// Fit [`DmlQte`] across all quantiles in `config.quantiles` on synchronized cross-fitting
    /// folds, emitting exact joint covariance and AutoInfer 2.0 `EstimateVec` contributions.
    ///
    /// - For `QteMethod::Pq`: pass `ml_g_clf = Some(...)`, `ml_m = ...`.
    /// - For `QteMethod::Lpq`: pass `z = Some(...)`, `ml_g_clf = Some(...)`, `ml_m_d = Some(...)`.
    /// - For `QteMethod::Cvar`: pass `ml_g_reg = Some(...)`, `ml_m = ...`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on missing required learners/instrument or underlying estimation errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "Unified QTE entry point supporting PQ, LPQ (with z/ml_m_d), and CVaR (with ml_g_reg)"
    )]
    pub fn fit(
        y: &[f64],
        d: &[f64],
        x: MatRef<'_, f64>,
        z: Option<&[f64]>,
        ml_g_clf: Option<&dyn ClassifierFactory>,
        ml_g_reg: Option<&dyn RegressorFactory>,
        ml_m: &dyn ClassifierFactory,
        ml_m_d: Option<&dyn ClassifierFactory>,
        config: &DmlQteConfig,
    ) -> SoResult<DmlExtResult> {
        let (n, _) = validate_x_and_y("DmlQte::fit", x, y)?;
        validate_binary_slice("DmlQte::fit d", d)?;
        validate_vec_len("DmlQte::fit d", d.len(), n)?;
        config.validate(n)?;

        let strata: Vec<i32> = match (config.method, z) {
            (QteMethod::Lpq, Some(zv)) => {
                validate_binary_slice("DmlQte::fit z", zv)?;
                validate_vec_len("DmlQte::fit z", zv.len(), n)?;
                (0..n)
                    .map(|i| i32::from(d[i] >= 0.5) + 2 * i32::from(zv[i] >= 0.5))
                    .collect()
            }
            (QteMethod::Lpq, None) => {
                return Err(SoError::InvalidInput(
                    "DmlQte::fit with QteMethod::Lpq requires instrument `z`".to_owned(),
                ));
            }
            _ => d.iter().map(|&v| i32::from(v >= 0.5)).collect(),
        };

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&strata),
            config.clusters.as_deref(),
            &mut rng,
        )?;

        let m = config.quantiles.len();
        let mut labels = Vec::with_capacity(m);
        let mut coef = Vec::with_capacity(m);
        let mut psi = Vec::with_capacity(m);
        let mut contribs = Vec::with_capacity(m);

        for (q_idx, &tau) in config.quantiles.iter().enumerate() {
            let mut q_cfg = DmlQuantileConfig {
                quantile: tau,
                treatment_level: 1,
                n_folds: config.n_folds,
                propensity: config.propensity.clone(),
                alpha: config.alpha,
                seed: config.seed,
                clusters: config.clusters.clone(),
            };
            let base_seed = 1000 * (q_idx as u64 + 1);
            let res1 = match config.method {
                QteMethod::Pq => {
                    let g = ml_g_clf.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Pq) requires `ml_g_clf` classifier".to_owned(),
                        )
                    })?;
                    fit_pq_with_folds(y, d, x, &folds, g, ml_m, &q_cfg, base_seed + 1)?
                }
                QteMethod::Lpq => {
                    let zv = z.ok_or_else(|| {
                        SoError::InvalidInput("DmlQte::fit (Lpq) requires `z`".to_owned())
                    })?;
                    let g = ml_g_clf.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Lpq) requires `ml_g_clf` classifier".to_owned(),
                        )
                    })?;
                    let md = ml_m_d.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Lpq) requires `ml_m_d` classifier".to_owned(),
                        )
                    })?;
                    fit_lpq_with_folds(y, d, zv, x, &folds, g, ml_m, md, &q_cfg, base_seed + 1)?
                }
                QteMethod::Cvar => {
                    let g = ml_g_reg.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Cvar) requires `ml_g_reg` regressor".to_owned(),
                        )
                    })?;
                    fit_cvar_with_folds(y, d, x, &folds, g, ml_m, &q_cfg, base_seed + 1)?
                }
            };

            q_cfg.treatment_level = 0;
            let res0 = match config.method {
                QteMethod::Pq => {
                    let g = ml_g_clf.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Pq) requires `ml_g_clf` classifier".to_owned(),
                        )
                    })?;
                    fit_pq_with_folds(y, d, x, &folds, g, ml_m, &q_cfg, base_seed + 501)?
                }
                QteMethod::Lpq => {
                    let zv = z.ok_or_else(|| {
                        SoError::InvalidInput("DmlQte::fit (Lpq) requires `z`".to_owned())
                    })?;
                    let g = ml_g_clf.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Lpq) requires `ml_g_clf` classifier".to_owned(),
                        )
                    })?;
                    let md = ml_m_d.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Lpq) requires `ml_m_d` classifier".to_owned(),
                        )
                    })?;
                    fit_lpq_with_folds(y, d, zv, x, &folds, g, ml_m, md, &q_cfg, base_seed + 501)?
                }
                QteMethod::Cvar => {
                    let g = ml_g_reg.ok_or_else(|| {
                        SoError::InvalidInput(
                            "DmlQte::fit (Cvar) requires `ml_g_reg` regressor".to_owned(),
                        )
                    })?;
                    fit_cvar_with_folds(y, d, x, &folds, g, ml_m, &q_cfg, base_seed + 501)?
                }
            };

            let delta = res1.coef[0] - res0.coef[0];
            let c_diff: Vec<f64> = res1.unit_contributions[0]
                .iter()
                .zip(res0.unit_contributions[0].iter())
                .map(|(&c1, &c0)| c1 - c0)
                .collect();
            let nf = n as f64;
            let psi_eff: Vec<f64> = c_diff.iter().map(|&ci| nf * ci).collect();

            labels.push(format!("qte(tau={tau:.3})"));
            coef.push(delta);
            psi.push(psi_eff);
            contribs.push(c_diff);
        }

        let jacobian = Mat::from_fn(m, m, |r, c| if r == c { -1.0 } else { 0.0 });
        assemble_dml_ext_result(
            "dml_qte",
            labels,
            coef,
            psi,
            jacobian,
            contribs,
            config.clusters.as_deref(),
            n,
            config.alpha,
        )
    }
}

// ============================================================================
// 4. DmlApos — Multi-Valued Discrete APO Vector & Causal Contrasts
// ============================================================================

/// Configuration for [`DmlApos`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlAposConfig {
    /// Number of shared $D$-stratified cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Propensity post-processing configuration (default `normalize_ipw = true`, `clip = 0.01`).
    pub propensity: PropensityConfig,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster identifiers (length $n$).
    pub clusters: Option<Vec<usize>>,
}

impl Default for DmlAposConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            propensity: PropensityConfig {
                normalize_ipw: true,
                ..PropensityConfig::default()
            },
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl DmlAposConfig {
    /// Create a fluent [`DmlAposConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlAposConfigBuilder {
        DmlAposConfigBuilder::default()
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlAposConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        self.propensity.validate()?;
        validate_alpha("DmlAposConfig", self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len("DmlAposConfig clusters", cl.len(), n)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlAposConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlAposConfigBuilder {
    config: DmlAposConfig,
}

impl DmlAposConfigBuilder {
    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set propensity post-processing configuration.
    #[must_use]
    pub fn with_propensity(mut self, propensity: PropensityConfig) -> Self {
        self.config.propensity = propensity;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set optional cluster identifiers.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Vec<usize>>) -> Self {
        self.config.clusters = clusters;
        self
    }
}

impl ConfigBuilder for DmlAposConfigBuilder {
    type Config = DmlAposConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlAposConfig::n_folds must be >= 2, got {}",
                self.config.n_folds
            )));
        }
        self.config.propensity.validate()?;
        validate_alpha("DmlAposConfig", self.config.alpha)?;
        Ok(self.config)
    }
}

/// Fitted multi-valued APO vector result with exact joint covariance and contrast construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlAposResult {
    /// Ordered discrete treatment levels $\{d_1, \dots, d_K\}$.
    pub levels: Vec<usize>,
    /// Underlying multi-coordinate [`DmlExtResult`] for $(\theta(d_1), \dots, \theta(d_K))$.
    pub result: DmlExtResult,
    /// Optional clusters preserved for exact clustered contrast inference.
    pub clusters: Option<Vec<usize>>,
}

impl DmlAposResult {
    /// Compute causal contrasts $\theta(d_k) - \theta(d_{\text{ref}})$ for every $d_k \ne d_{\text{ref}}$
    /// using exact paired unit contributions $c_{i,k} - c_{i,\text{ref}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `ref_level` is not in `self.levels` or only one arm exists.
    pub fn causal_contrast(&self, ref_level: usize) -> SoResult<DmlExtResult> {
        let Some(ref_idx) = self.levels.iter().position(|&lvl| lvl == ref_level) else {
            return Err(SoError::InvalidInput(format!(
                "DmlAposResult::causal_contrast: ref_level {ref_level} not found in {:?}",
                self.levels
            )));
        };
        if self.levels.len() < 2 {
            return Err(SoError::InvalidInput(
                "DmlAposResult::causal_contrast requires at least 2 treatment levels".to_owned(),
            ));
        }
        let mut labels = Vec::with_capacity(self.levels.len() - 1);
        let mut coef = Vec::with_capacity(self.levels.len() - 1);
        let mut psi = Vec::with_capacity(self.levels.len() - 1);
        let mut contribs = Vec::with_capacity(self.levels.len() - 1);
        let nf = self.result.n_units as f64;

        for (k, &lvl) in self.levels.iter().enumerate() {
            if k == ref_idx {
                continue;
            }
            labels.push(format!("contrast({lvl} - {ref_level})"));
            coef.push(self.result.coef[k] - self.result.coef[ref_idx]);
            let c_diff: Vec<f64> = self.result.unit_contributions[k]
                .iter()
                .zip(self.result.unit_contributions[ref_idx].iter())
                .map(|(&ck, &cr)| ck - cr)
                .collect();
            psi.push(c_diff.iter().map(|&ci| nf * ci).collect());
            contribs.push(c_diff);
        }
        let p = coef.len();
        let jacobian = Mat::from_fn(p, p, |r, c| if r == c { -1.0 } else { 0.0 });
        assemble_dml_ext_result(
            "dml_apos_contrast",
            labels,
            coef,
            psi,
            jacobian,
            contribs,
            self.clusters.as_deref(),
            self.result.n_obs,
            self.result.alpha,
        )
    }

    /// Convert coordinate `0` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate`].
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.result.to_estimate(sample)
    }

    /// Convert coordinate `index` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_at`].
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        self.result.to_estimate_at(sample, index)
    }

    /// Convert all APO coordinates into a joint AutoInfer 2.0 [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_vec`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.result.to_estimate_vec(sample)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.result.summary()
    }
}

/// Multi-valued discrete Average Potential Outcomes DoubleML estimator (`DoubleMLAPOS`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlApos;

impl DmlApos {
    /// Create a fluent [`DmlAposConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlAposConfigBuilder {
        DmlAposConfigBuilder::default()
    }

    /// Fit [`DmlApos`] across discrete treatment `levels` on shared $D$-stratified cross-fitting folds.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty/duplicate `levels`, insufficient observations per arm, or invalid inputs.
    pub fn fit(
        y: &[f64],
        d: &[usize],
        x: MatRef<'_, f64>,
        levels: &[usize],
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlAposConfig,
    ) -> SoResult<DmlAposResult> {
        let (n, _) = validate_x_and_y("DmlApos::fit", x, y)?;
        validate_vec_len("DmlApos::fit d", d.len(), n)?;
        config.validate(n)?;
        if levels.is_empty() {
            return Err(SoError::InvalidInput(
                "DmlApos::fit requires at least one treatment level".to_owned(),
            ));
        }
        for (idx, &lvl) in levels.iter().enumerate() {
            if levels[..idx].contains(&lvl) {
                return Err(SoError::InvalidInput(format!(
                    "DmlApos::fit received duplicate treatment level {lvl}"
                )));
            }
            let cnt = d.iter().filter(|&&di| di == lvl).count();
            if cnt < 2 {
                return Err(SoError::InsufficientObservations {
                    context: format!("DmlApos::fit arm level {lvl}"),
                    required: 2,
                    actual: cnt,
                });
            }
        }

        let strata: Vec<i32> = d.iter().map(|&v| v as i32).collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            Some(&strata),
            config.clusters.as_deref(),
            &mut rng,
        )?;

        let k_arms = levels.len();
        let nf = n as f64;
        let mut labels = Vec::with_capacity(k_arms);
        let mut coef = Vec::with_capacity(k_arms);
        let mut psi = Vec::with_capacity(k_arms);
        let mut contribs = Vec::with_capacity(k_arms);

        for (arm_idx, &lvl) in levels.iter().enumerate() {
            let ind: Vec<f64> = d
                .iter()
                .map(|&di| if di == lvl { 1.0 } else { 0.0 })
                .collect();
            let arm_mask: Vec<bool> = d.iter().map(|&di| di == lvl).collect();

            let g_hat = cross_fit_subset_regressor(
                x,
                y,
                Some(&arm_mask),
                &folds,
                ml_g,
                config.seed.wrapping_add(10 + 2 * arm_idx as u64),
            )?;
            let m_raw = cross_fit_classifier(
                x,
                &ind,
                &folds,
                ml_m,
                1e-12,
                config.seed.wrapping_add(11 + 2 * arm_idx as u64),
            )?;
            let mut prop_cfg = config.propensity.clone();
            let do_norm = prop_cfg.normalize_ipw;
            prop_cfg.normalize_ipw = false;
            let prop_res = PropensityProcessor::process(&m_raw, &ind, Some(&folds), &prop_cfg)?;
            let m_adj = if do_norm {
                normalize_ipw_single_arm(&ind, &prop_res.processed, None)?
            } else {
                prop_res.processed
            };

            let psi_b: Vec<f64> = (0..n)
                .map(|i| {
                    if ind[i] >= 0.5 {
                        g_hat[i] + (y[i] - g_hat[i]) / m_adj[i].max(1e-12)
                    } else {
                        g_hat[i]
                    }
                })
                .collect();
            let theta_k = psi_b.iter().sum::<f64>() / nf;
            let psi_k: Vec<f64> = psi_b.iter().map(|&b| b - theta_k).collect();
            let c_k: Vec<f64> = psi_k.iter().map(|&v| v / nf).collect();

            labels.push(format!("apo(d={lvl})"));
            coef.push(theta_k);
            psi.push(psi_k);
            contribs.push(c_k);
        }

        let jacobian = Mat::from_fn(k_arms, k_arms, |r, c| if r == c { -1.0 } else { 0.0 });
        let result = assemble_dml_ext_result(
            "dml_apos",
            labels,
            coef,
            psi,
            jacobian,
            contribs,
            config.clusters.as_deref(),
            n,
            config.alpha,
        )?;

        Ok(DmlAposResult {
            levels: levels.to_vec(),
            result,
            clusters: config.clusters.clone(),
        })
    }
}

// ============================================================================
// 5. DmlDidMulti — Staggered Multi-Period DiD ATT(g, t)
// ============================================================================

/// Control group definition for [`DmlDidMulti`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DidControlGroup {
    /// Use only never-treated units ($G_i = \infty$, default).
    #[default]
    NeverTreated,
    /// Use never-treated and not-yet-treated units ($G_i > t_{\min(\operatorname{idx}(\max(t_{\text{eval}}, g)) + \delta, T - 1)}$).
    NotYetTreated,
}

/// Pre-treatment baseline period grid rule for [`DmlDidMulti`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DidPrePeriodMode {
    /// Varying pre-period before treatment ($t_{\text{eval}} - 1$) and $g - 1 - \delta$ post-treatment (default).
    #[default]
    Standard,
    /// Universal baseline $t_{\text{pre}} = t_{\operatorname{idx}(g) - 1 - \delta}$ for all evaluation periods.
    Universal,
    /// All valid pre-periods $t_{\text{pre}} < \min(g - \delta, t_{\text{eval}})$.
    All,
}

/// Score formulation for [`DmlDidMulti`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DidScoreKind {
    /// Observational doubly-robust Sant'Anna–Zhao score with propensity weighting (default).
    #[default]
    Observational,
    /// Randomized/experimental treatment assignment score.
    Experimental,
}

/// Configuration for [`DmlDidMulti`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlDidMultiConfig {
    /// Control group selection (`NeverTreated` or `NotYetTreated`).
    pub control_group: DidControlGroup,
    /// Pre-period grid strategy (`Standard`, `Universal`, or `All`).
    pub pre_period_mode: DidPrePeriodMode,
    /// Score kind (`Observational` or `Experimental`).
    pub score: DidScoreKind,
    /// Number of anticipation periods $\delta \ge 0$ (default `0`).
    pub anticipation: usize,
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Propensity post-processing configuration (`normalize_ipw` controls Hájek vs unnormalized DiD score).
    pub propensity: PropensityConfig,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for DmlDidMultiConfig {
    fn default() -> Self {
        Self {
            control_group: DidControlGroup::NeverTreated,
            pre_period_mode: DidPrePeriodMode::Standard,
            score: DidScoreKind::Observational,
            anticipation: 0,
            n_folds: 5,
            propensity: PropensityConfig {
                normalize_ipw: true,
                ..PropensityConfig::default()
            },
            alpha: 0.05,
            seed: 42,
        }
    }
}

impl DmlDidMultiConfig {
    /// Create a fluent [`DmlDidMultiConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlDidMultiConfigBuilder {
        DmlDidMultiConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DmlDidMultiConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        self.propensity.validate()?;
        validate_alpha("DmlDidMultiConfig", self.alpha)
    }
}

/// Fluent [`ConfigBuilder`] for [`DmlDidMultiConfig`].
#[derive(Debug, Clone, Default)]
pub struct DmlDidMultiConfigBuilder {
    config: DmlDidMultiConfig,
}

impl DmlDidMultiConfigBuilder {
    /// Set control group definition (`NeverTreated` or `NotYetTreated`).
    #[must_use]
    pub fn with_control_group(mut self, control_group: DidControlGroup) -> Self {
        self.config.control_group = control_group;
        self
    }

    /// Set pre-period baseline grid rule.
    #[must_use]
    pub fn with_pre_period_mode(mut self, mode: DidPrePeriodMode) -> Self {
        self.config.pre_period_mode = mode;
        self
    }

    /// Set score kind (`Observational` or `Experimental`).
    #[must_use]
    pub fn with_score(mut self, score: DidScoreKind) -> Self {
        self.config.score = score;
        self
    }

    /// Set anticipation periods $\delta$.
    #[must_use]
    pub fn with_anticipation(mut self, anticipation: usize) -> Self {
        self.config.anticipation = anticipation;
        self
    }

    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set propensity post-processing configuration.
    #[must_use]
    pub fn with_propensity(mut self, propensity: PropensityConfig) -> Self {
        self.config.propensity = propensity;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for DmlDidMultiConfigBuilder {
    type Config = DmlDidMultiConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Identifier of an estimated $(g, t_{\text{pre}}, t_{\text{eval}})$ cell in [`DmlDidMultiResult`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DidCellKey {
    /// Treated cohort $g$.
    pub cohort: i64,
    /// Baseline pre-treatment period $t_{\text{pre}}$.
    pub t_pre: i64,
    /// Evaluation period $t_{\text{eval}}$.
    pub t_eval: i64,
    /// Relative event-time index $\operatorname{idx}(t_{\text{eval}}) - \operatorname{idx}(g)$.
    pub event_time: i64,
    /// Number of treated units in cohort $g$ (used for cohort-share aggregation weights).
    pub cohort_size: usize,
}

/// Fitted staggered multi-period DiD result with exact cell-level and aggregated inference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmlDidMultiResult {
    /// Ordered cell metadata aligned 1-to-1 with `result.coef`.
    pub cells: Vec<DidCellKey>,
    /// Multi-coordinate [`DmlExtResult`] aligned to the $N_{\text{id}}$ panel units.
    pub result: DmlExtResult,
}

impl DmlDidMultiResult {
    fn aggregate_by_groups(
        &self,
        estimator_name: &str,
        groups: BTreeMap<String, Vec<(usize, f64)>>,
    ) -> SoResult<DmlExtResult> {
        if groups.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: format!("{estimator_name} aggregation cells"),
                required: 1,
                actual: 0,
            });
        }
        let n_units = self.result.n_units;
        let nf = n_units as f64;
        let mut labels = Vec::with_capacity(groups.len());
        let mut coef = Vec::with_capacity(groups.len());
        let mut psi = Vec::with_capacity(groups.len());
        let mut contribs = Vec::with_capacity(groups.len());

        for (label, items) in groups {
            let w_sum: f64 = items.iter().map(|&(_, w)| w).sum();
            let mut est = 0.0_f64;
            let mut c_agg = vec![0.0_f64; n_units];
            for (cell_idx, w) in items {
                let wn = w / w_sum;
                est += wn * self.result.coef[cell_idx];
                for i in 0..n_units {
                    c_agg[i] += wn * self.result.unit_contributions[cell_idx][i];
                }
            }
            labels.push(label);
            coef.push(est);
            psi.push(c_agg.iter().map(|&ci| nf * ci).collect());
            contribs.push(c_agg);
        }

        let p = coef.len();
        let jacobian = Mat::from_fn(p, p, |r, c| if r == c { -1.0 } else { 0.0 });
        assemble_dml_ext_result(
            estimator_name,
            labels,
            coef,
            psi,
            jacobian,
            contribs,
            None,
            self.result.n_obs,
            self.result.alpha,
        )
    }

    /// Aggregate $ATT(g, t)$ cells by relative event time $e = \operatorname{idx}(t_{\text{eval}}) - \operatorname{idx}(g)$
    /// weighted by cohort sizes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if no cells are available.
    pub fn aggregate_event_study(&self) -> SoResult<DmlExtResult> {
        let mut by_e: BTreeMap<i64, Vec<(usize, f64)>> = BTreeMap::new();
        for (idx, cell) in self.cells.iter().enumerate() {
            by_e.entry(cell.event_time)
                .or_default()
                .push((idx, cell.cohort_size as f64));
        }
        let groups: BTreeMap<String, Vec<(usize, f64)>> = by_e
            .into_iter()
            .map(|(e, v)| (format!("e={e:+}"), v))
            .collect();
        self.aggregate_by_groups("dml_did_event_study", groups)
    }

    /// Aggregate post-treatment ($t_{\text{eval}} \ge g$) $ATT(g, t)$ cells by treated cohort $g$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if no post-treatment cells exist.
    pub fn aggregate_group(&self) -> SoResult<DmlExtResult> {
        let mut by_g: BTreeMap<i64, Vec<(usize, f64)>> = BTreeMap::new();
        for (idx, cell) in self.cells.iter().enumerate() {
            if cell.t_eval >= cell.cohort {
                by_g.entry(cell.cohort).or_default().push((idx, 1.0));
            }
        }
        let groups: BTreeMap<String, Vec<(usize, f64)>> = by_g
            .into_iter()
            .map(|(g, v)| (format!("g={g}"), v))
            .collect();
        self.aggregate_by_groups("dml_did_group", groups)
    }

    /// Aggregate post-treatment ($t_{\text{eval}} \ge g$) $ATT(g, t)$ cells by calendar period $t_{\text{eval}}$,
    /// weighted by cohort sizes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if no post-treatment cells exist.
    pub fn aggregate_calendar(&self) -> SoResult<DmlExtResult> {
        let mut by_t: BTreeMap<i64, Vec<(usize, f64)>> = BTreeMap::new();
        for (idx, cell) in self.cells.iter().enumerate() {
            if cell.t_eval >= cell.cohort {
                by_t.entry(cell.t_eval)
                    .or_default()
                    .push((idx, cell.cohort_size as f64));
            }
        }
        let groups: BTreeMap<String, Vec<(usize, f64)>> = by_t
            .into_iter()
            .map(|(t, v)| (format!("t={t}"), v))
            .collect();
        self.aggregate_by_groups("dml_did_calendar", groups)
    }

    /// Convert cell `0` into an AutoInfer 2.0 [`Estimate`] aligned to the $N_{\text{id}}$-unit [`Sample`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate`].
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.result.to_estimate(sample)
    }

    /// Convert cell `index` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_at`].
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        self.result.to_estimate_at(sample, index)
    }

    /// Convert all cells into a joint AutoInfer 2.0 [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_vec`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.result.to_estimate_vec(sample)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.result.summary()
    }
}

/// Staggered Multi-Period Difference-in-Differences DoubleML estimator (`DoubleMLDIDMulti`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DmlDidMulti;

impl DmlDidMulti {
    /// Create a fluent [`DmlDidMultiConfigBuilder`].
    #[must_use]
    pub fn builder() -> DmlDidMultiConfigBuilder {
        DmlDidMultiConfigBuilder::default()
    }

    /// Fit [`DmlDidMulti`] on a balanced panel of $N_{\text{id}}$ units across $T$ strictly
    /// increasing `time_periods`.
    ///
    /// - `y`: $N_{\text{id}} \times T$ matrix of outcomes $Y_{i, t}$
    /// - `time_periods`: length-$T$ strictly increasing period labels
    /// - `cohorts`: length-$N_{\text{id}}$ first-treatment period per unit (`None` = never-treated)
    /// - `x`: $N_{\text{id}} \times p$ pre-treatment covariate matrix
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, unsorted `time_periods`, or no valid $(g, t)$ cells.
    pub fn fit(
        y: MatRef<'_, f64>,
        time_periods: &[i64],
        cohorts: &[Option<i64>],
        x: MatRef<'_, f64>,
        ml_g: &dyn RegressorFactory,
        ml_m: &dyn ClassifierFactory,
        config: &DmlDidMultiConfig,
    ) -> SoResult<DmlDidMultiResult> {
        config.validate()?;
        let n_id = y.nrows();
        let t_len = y.ncols();
        if n_id < 4 || t_len < 2 {
            return Err(SoError::InsufficientObservations {
                context: "DmlDidMulti::fit panel (n_units >= 4, n_periods >= 2)".to_owned(),
                required: 4,
                actual: n_id,
            });
        }
        validate_finite_mat("DmlDidMulti::fit y", y)?;
        validate_vec_len("DmlDidMulti::fit time_periods", time_periods.len(), t_len)?;
        validate_vec_len("DmlDidMulti::fit cohorts", cohorts.len(), n_id)?;
        if x.nrows() != n_id || x.ncols() == 0 {
            return Err(SoError::DimensionMismatch {
                context: "DmlDidMulti::fit x".to_owned(),
                expected: n_id,
                actual: x.nrows(),
            });
        }
        validate_finite_mat("DmlDidMulti::fit x", x)?;
        for w in time_periods.windows(2) {
            if w[1] <= w[0] {
                return Err(SoError::InvalidInput(
                    "DmlDidMulti::fit: time_periods must be strictly increasing".to_owned(),
                ));
            }
        }

        let period_to_idx: BTreeMap<i64, usize> = time_periods
            .iter()
            .enumerate()
            .map(|(idx, &t)| (t, idx))
            .collect();

        let mut treated_cohorts = BTreeSet::new();
        for &c in cohorts {
            if let Some(g) = c
                && period_to_idx.contains_key(&g)
            {
                treated_cohorts.insert(g);
            }
        }

        let delta = config.anticipation;
        let mut cell_specs: Vec<(i64, usize, usize, usize)> = Vec::new();
        for g in treated_cohorts {
            let g_idx = period_to_idx[&g];
            if g_idx < 1 + delta {
                continue;
            }
            let base_pre_idx = g_idx - 1 - delta;
            match config.pre_period_mode {
                DidPrePeriodMode::Standard => {
                    for eval_idx in 1..t_len {
                        let pre_idx = if eval_idx >= g_idx - delta {
                            base_pre_idx
                        } else {
                            eval_idx - 1
                        };
                        if pre_idx != eval_idx {
                            cell_specs.push((g, g_idx, pre_idx, eval_idx));
                        }
                    }
                }
                DidPrePeriodMode::Universal => {
                    for eval_idx in 0..t_len {
                        if eval_idx != base_pre_idx {
                            cell_specs.push((g, g_idx, base_pre_idx, eval_idx));
                        }
                    }
                }
                DidPrePeriodMode::All => {
                    for eval_idx in 1..t_len {
                        let max_pre = (g_idx - delta).min(eval_idx);
                        for pre_idx in 0..max_pre {
                            cell_specs.push((g, g_idx, pre_idx, eval_idx));
                        }
                    }
                }
            }
        }

        let mut cells = Vec::new();
        let mut labels = Vec::new();
        let mut coef = Vec::new();
        let mut psi = Vec::new();
        let mut contribs = Vec::new();

        for (cell_ord, &(g, g_idx, pre_idx, eval_idx)) in cell_specs.iter().enumerate() {
            let t_pre = time_periods[pre_idx];
            let t_eval = time_periods[eval_idx];
            let cutoff_idx = eval_idx.max(g_idx).saturating_add(delta).min(t_len - 1);
            let cutoff_t = time_periods[cutoff_idx];

            let mut active_rows = Vec::new();
            let mut d_sub = Vec::new();
            let mut dy_sub = Vec::new();
            let mut n_treated = 0usize;
            let mut n_control = 0usize;

            for i in 0..n_id {
                let is_t = cohorts[i] == Some(g);
                let is_c = match config.control_group {
                    DidControlGroup::NeverTreated => cohorts[i].is_none(),
                    DidControlGroup::NotYetTreated => match cohorts[i] {
                        None => true,
                        Some(gi) => gi > cutoff_t,
                    },
                };
                if is_t || is_c {
                    active_rows.push(i);
                    d_sub.push(if is_t { 1.0 } else { 0.0 });
                    dy_sub.push(y[(i, eval_idx)] - y[(i, pre_idx)]);
                    if is_t {
                        n_treated += 1;
                    } else {
                        n_control += 1;
                    }
                }
            }

            if n_treated < config.n_folds.max(2) || n_control < config.n_folds.max(2) {
                continue;
            }

            let n_sub = active_rows.len();
            let x_sub = subset_mat(x, &active_rows);
            let strata_sub: Vec<i32> = d_sub.iter().map(|&v| i32::from(v >= 0.5)).collect();
            let cell_seed = config.seed.wrapping_add(100 * (cell_ord as u64 + 1));
            let mut cell_rng = SoRng::seed(cell_seed);
            let folds = build_folds(
                n_sub,
                config.n_folds,
                Some(&strata_sub),
                None,
                &mut cell_rng,
            )?;

            let ctrl_mask: Vec<bool> = d_sub.iter().map(|&v| v < 0.5).collect();
            let g0_hat = cross_fit_subset_regressor(
                x_sub.as_ref(),
                &dy_sub,
                Some(&ctrl_mask),
                &folds,
                ml_g,
                cell_seed.wrapping_add(1),
            )?;

            let nsf = n_sub as f64;
            let d_bar = d_sub.iter().sum::<f64>() / nsf;

            let (psi_a_sub, psi_b_sub) = match config.score {
                DidScoreKind::Observational => {
                    let m_raw = cross_fit_classifier(
                        x_sub.as_ref(),
                        &d_sub,
                        &folds,
                        ml_m,
                        1e-12,
                        cell_seed.wrapping_add(2),
                    )?;
                    let mut p_cfg = config.propensity.clone();
                    let do_hajek = p_cfg.normalize_ipw;
                    p_cfg.normalize_ipw = false;
                    let p_res = PropensityProcessor::process(&m_raw, &d_sub, Some(&folds), &p_cfg)?;
                    let m_hat = p_res.processed;

                    let psi_a_s: Vec<f64> = d_sub.iter().map(|&di| -di / d_bar).collect();
                    let psi_b_s: Vec<f64> = if do_hajek {
                        let w0: Vec<f64> = (0..n_sub)
                            .map(|i| (1.0 - d_sub[i]) * m_hat[i] / (1.0 - m_hat[i]).max(1e-12))
                            .collect();
                        let w0_bar = w0.iter().sum::<f64>() / nsf;
                        if w0_bar <= 1e-12 {
                            return Err(SoError::NumericalInstability(format!(
                                "DmlDidMulti cell (g={g}, t={t_eval}): zero control IPW sum"
                            )));
                        }
                        (0..n_sub)
                            .map(|i| (d_sub[i] / d_bar - w0[i] / w0_bar) * (dy_sub[i] - g0_hat[i]))
                            .collect()
                    } else {
                        (0..n_sub)
                            .map(|i| {
                                ((d_sub[i] - m_hat[i]) / (d_bar * (1.0 - m_hat[i]).max(1e-12)))
                                    * (dy_sub[i] - g0_hat[i])
                            })
                            .collect()
                    };
                    (psi_a_s, psi_b_s)
                }
                DidScoreKind::Experimental => {
                    let trt_mask: Vec<bool> = d_sub.iter().map(|&v| v >= 0.5).collect();
                    let g1_hat = cross_fit_subset_regressor(
                        x_sub.as_ref(),
                        &dy_sub,
                        Some(&trt_mask),
                        &folds,
                        ml_g,
                        cell_seed.wrapping_add(3),
                    )?;
                    let psi_a_s = vec![-1.0_f64; n_sub];
                    let psi_b_s: Vec<f64> = (0..n_sub)
                        .map(|i| {
                            let di = d_sub[i];
                            (di / d_bar - 1.0) * g0_hat[i]
                                + (1.0 - di / d_bar) * g1_hat[i]
                                + (di / d_bar - (1.0 - di) / (1.0 - d_bar))
                                    * (dy_sub[i] - g0_hat[i])
                        })
                        .collect();
                    (psi_a_s, psi_b_s)
                }
            };

            let j_sub = psi_a_sub.iter().sum::<f64>() / nsf;
            let b_sub = psi_b_sub.iter().sum::<f64>() / nsf;
            if j_sub.abs() <= 1e-12 {
                continue;
            }
            let theta_cell = -b_sub / j_sub;

            // Zero-fill onto full N_id unit alignment so EstimateVec cross-cell covariance is exact.
            let mut psi_full = vec![0.0_f64; n_id];
            let mut c_full = vec![0.0_f64; n_id];
            for (loc, &unit_idx) in active_rows.iter().enumerate() {
                let p_val = psi_a_sub[loc] * theta_cell + psi_b_sub[loc];
                psi_full[unit_idx] = p_val;
                c_full[unit_idx] = -(p_val / j_sub) / nsf;
            }

            cells.push(DidCellKey {
                cohort: g,
                t_pre,
                t_eval,
                event_time: (eval_idx as i64) - (g_idx as i64),
                cohort_size: n_treated,
            });
            labels.push(format!("att(g={g},t={t_eval},pre={t_pre})"));
            coef.push(theta_cell);
            psi.push(psi_full);
            contribs.push(c_full);
        }

        if cells.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "DmlDidMulti::fit valid (g, t) cells".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let m = cells.len();
        let jacobian = Mat::from_fn(m, m, |r, c| if r == c { -1.0 } else { 0.0 });
        let result = assemble_dml_ext_result(
            "dml_did_multi",
            labels,
            coef,
            psi,
            jacobian,
            contribs,
            None,
            n_id * t_len,
            config.alpha,
        )?;

        Ok(DmlDidMultiResult { cells, result })
    }
}

// ============================================================================
// 6. OrthoIv — Orthogonal Instrumental Variable CATE Estimator
// ============================================================================

/// Configuration for [`OrthoIv`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrthoIvConfig {
    /// Use optimal instrument projection $\tilde{Z} = \hat{h}(X, W, Z) - \hat{f}(X, W)$
    /// instead of direct residualization $\tilde{Z} = Z - \hat{m}(X, W)$ (default `false`).
    pub projection: bool,
    /// Include an intercept in the heterogeneity feature map $\phi(X)$ (default `true`).
    pub fit_intercept: bool,
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
    /// Optional cluster identifiers (length $n$).
    pub clusters: Option<Vec<usize>>,
}

impl Default for OrthoIvConfig {
    fn default() -> Self {
        Self {
            projection: false,
            fit_intercept: true,
            n_folds: 5,
            alpha: 0.05,
            seed: 42,
            clusters: None,
        }
    }
}

impl OrthoIvConfig {
    /// Create a fluent [`OrthoIvConfigBuilder`].
    #[must_use]
    pub fn builder() -> OrthoIvConfigBuilder {
        OrthoIvConfigBuilder::default()
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "OrthoIvConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        validate_alpha("OrthoIvConfig", self.alpha)?;
        if let Some(ref cl) = self.clusters {
            validate_vec_len("OrthoIvConfig clusters", cl.len(), n)?;
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`OrthoIvConfig`].
#[derive(Debug, Clone, Default)]
pub struct OrthoIvConfigBuilder {
    config: OrthoIvConfig,
}

impl OrthoIvConfigBuilder {
    /// Enable or disable optimal instrument projection (`projection = true`).
    #[must_use]
    pub fn with_projection(mut self, projection: bool) -> Self {
        self.config.projection = projection;
        self
    }

    /// Include or omit intercept in $\phi(X)$.
    #[must_use]
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.config.fit_intercept = fit_intercept;
        self
    }

    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set optional cluster identifiers.
    #[must_use]
    pub fn with_clusters(mut self, clusters: Option<Vec<usize>>) -> Self {
        self.config.clusters = clusters;
        self
    }
}

impl ConfigBuilder for OrthoIvConfigBuilder {
    type Config = OrthoIvConfig;

    fn build(self) -> SoResult<Self::Config> {
        if self.config.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "OrthoIvConfig::n_folds must be >= 2, got {}",
                self.config.n_folds
            )));
        }
        validate_alpha("OrthoIvConfig", self.config.alpha)?;
        Ok(self.config)
    }
}

/// Fitted [`OrthoIv`] CATE result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrthoIvResult {
    /// Underlying parameter inference result ($\text{vec}(\Theta) \in \mathbb{R}^{p_\phi \cdot d_t}$).
    pub result: DmlExtResult,
    /// Number of heterogeneity features $p_x$ (excluding intercept).
    pub n_het_features: usize,
    /// Number of treatments $d_t$.
    pub n_treatments: usize,
    /// Whether an intercept was prepended to $\phi(X)$.
    pub fit_intercept: bool,
}

impl OrthoIvResult {
    /// Predict heterogeneous treatment effects $\hat{\tau}(X_{\text{new}}) \in \mathbb{R}^{n_{\text{new}} \times d_t}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn effect(&self, x_het: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x_het.ncols() != self.n_het_features {
            return Err(SoError::DimensionMismatch {
                context: "OrthoIvResult::effect x_het columns".to_owned(),
                expected: self.n_het_features,
                actual: x_het.ncols(),
            });
        }
        validate_finite_mat("OrthoIvResult::effect x_het", x_het)?;
        let n_new = x_het.nrows();
        let p_phi = self.n_het_features + usize::from(self.fit_intercept);
        let d_t = self.n_treatments;
        Ok(Mat::from_fn(n_new, d_t, |i, k| {
            let mut acc = 0.0_f64;
            for f in 0..p_phi {
                let phi_val = if self.fit_intercept {
                    if f == 0 { 1.0 } else { x_het[(i, f - 1)] }
                } else {
                    x_het[(i, f)]
                };
                acc += phi_val * self.result.coef[f * d_t + k];
            }
            acc
        }))
    }

    /// Convert coordinate `0` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate`].
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.result.to_estimate(sample)
    }

    /// Convert coordinate `index` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_at`].
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        self.result.to_estimate_at(sample, index)
    }

    /// Convert all CATE parameters into a joint AutoInfer 2.0 [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_vec`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.result.to_estimate_vec(sample)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.result.summary()
    }
}

/// Orthogonal Instrumental Variable CATE estimator (`EconML` `OrthoIV`).
#[derive(Debug, Clone, Copy, Default)]
pub struct OrthoIv;

impl OrthoIv {
    /// Create a fluent [`OrthoIvConfigBuilder`].
    #[must_use]
    pub fn builder() -> OrthoIvConfigBuilder {
        OrthoIvConfigBuilder::default()
    }

    /// Fit [`OrthoIv`] for outcome `y`, endogenous treatment(s) `t` ($n \times d_t$),
    /// instrument(s) `z` ($n \times d_z$, $d_z \ge d_t$), heterogeneity features `x_het`
    /// ($n \times p_x$), and optional controls `w_ctrl`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, under-identification ($d_z < d_t$),
    /// weak instruments (singular Jacobian), or nuisance fitting errors.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical OrthoIV signature accepting y, t, z, x_het, w_ctrl, three nuisance learners, and config"
    )]
    pub fn fit(
        y: &[f64],
        t: MatRef<'_, f64>,
        z: MatRef<'_, f64>,
        x_het: MatRef<'_, f64>,
        w_ctrl: Option<MatRef<'_, f64>>,
        ml_y: &dyn RegressorFactory,
        ml_t: &dyn RegressorFactory,
        ml_z: &dyn RegressorFactory,
        config: &OrthoIvConfig,
    ) -> SoResult<OrthoIvResult> {
        let (n, p_x) = validate_x_and_y("OrthoIv::fit", x_het, y)?;
        let d_t = t.ncols();
        let d_z = z.ncols();
        if t.nrows() != n || d_t == 0 {
            return Err(SoError::DimensionMismatch {
                context: "OrthoIv::fit t".to_owned(),
                expected: n,
                actual: t.nrows(),
            });
        }
        if z.nrows() != n || d_z < d_t {
            return Err(SoError::InvalidInput(format!(
                "OrthoIv::fit requires d_z >= d_t and z.nrows() == n, got d_z={d_z}, d_t={d_t}"
            )));
        }
        validate_finite_mat("OrthoIv::fit t", t)?;
        validate_finite_mat("OrthoIv::fit z", z)?;
        config.validate(n)?;

        let xw = match w_ctrl {
            Some(w) => {
                validate_finite_mat("OrthoIv::fit w_ctrl", w)?;
                hstack_mats(x_het, w)?
            }
            None => Mat::from_fn(n, p_x, |i, j| x_het[(i, j)]),
        };

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(
            n,
            config.n_folds,
            None,
            config.clusters.as_deref(),
            &mut rng,
        )?;

        let q_hat = cross_fit_regressor(xw.as_ref(), y, &folds, ml_y, config.seed.wrapping_add(1))?;
        let y_tilde: Vec<f64> = y
            .iter()
            .zip(q_hat.iter())
            .map(|(&yi, &qi)| yi - qi)
            .collect();

        let mut t_tilde = Vec::with_capacity(d_t);
        let mut f_hats = Vec::with_capacity(d_t);
        for k in 0..d_t {
            let tk: Vec<f64> = (0..n).map(|i| t[(i, k)]).collect();
            let fk = cross_fit_regressor(
                xw.as_ref(),
                &tk,
                &folds,
                ml_t,
                config.seed.wrapping_add(10 + k as u64),
            )?;
            t_tilde.push(
                tk.iter()
                    .zip(fk.iter())
                    .map(|(&a, &b)| a - b)
                    .collect::<Vec<_>>(),
            );
            f_hats.push(fk);
        }

        let z_tilde: Vec<Vec<f64>> = if config.projection {
            let xwz = hstack_mats(xw.as_ref(), z)?;
            let mut out = Vec::with_capacity(d_t);
            for k in 0..d_t {
                let tk: Vec<f64> = (0..n).map(|i| t[(i, k)]).collect();
                let hk = cross_fit_regressor(
                    xwz.as_ref(),
                    &tk,
                    &folds,
                    ml_z,
                    config.seed.wrapping_add(100 + k as u64),
                )?;
                out.push(
                    hk.iter()
                        .zip(f_hats[k].iter())
                        .map(|(&h, &f)| h - f)
                        .collect(),
                );
            }
            out
        } else {
            let mut out = Vec::with_capacity(d_z);
            for k in 0..d_z {
                let zk: Vec<f64> = (0..n).map(|i| z[(i, k)]).collect();
                let mk = cross_fit_regressor(
                    xw.as_ref(),
                    &zk,
                    &folds,
                    ml_z,
                    config.seed.wrapping_add(100 + k as u64),
                )?;
                out.push(zk.iter().zip(mk.iter()).map(|(&a, &b)| a - b).collect());
            }
            out
        };

        let d_zt = z_tilde.len();
        let p_phi = p_x + usize::from(config.fit_intercept);
        let p_param = p_phi * d_t;
        let p_inst = p_phi * d_zt;

        let a_mat = Mat::from_fn(n, p_param, |i, col| {
            let f = col / d_t;
            let k = col % d_t;
            let phi_v = if config.fit_intercept {
                if f == 0 { 1.0 } else { x_het[(i, f - 1)] }
            } else {
                x_het[(i, f)]
            };
            phi_v * t_tilde[k][i]
        });
        let b_mat = Mat::from_fn(n, p_inst, |i, col| {
            let f = col / d_zt;
            let k = col % d_zt;
            let phi_v = if config.fit_intercept {
                if f == 0 { 1.0 } else { x_het[(i, f - 1)] }
            } else {
                x_het[(i, f)]
            };
            phi_v * z_tilde[k][i]
        });

        let a_hat = if p_inst == p_param {
            b_mat
        } else {
            // Optimal 2SLS projection: A_hat = B (B^T B)^{-1} B^T A
            let qr = ColPivQrSolver::factor(b_mat.as_ref(), None)?;
            let mut proj = Mat::<f64>::zeros(n, p_param);
            for c in 0..p_param {
                let ac: Vec<f64> = (0..n).map(|i| a_mat[(i, c)]).collect();
                let pi_c = col_to_vec(qr.solve_ls(col_ref_from_slice(&ac))?.as_ref());
                let fitted = so_linalg::mat_vec_mul(b_mat.as_ref(), &pi_c)?;
                for i in 0..n {
                    proj[(i, c)] = fitted[i];
                }
            }
            proj
        };

        let nf = n as f64;
        let mut jacobian = Mat::<f64>::zeros(p_param, p_param);
        let mut rhs = vec![0.0_f64; p_param];
        for r in 0..p_param {
            for c in 0..p_param {
                let mut acc = 0.0_f64;
                for i in 0..n {
                    acc += -a_hat[(i, r)] * a_mat[(i, c)];
                }
                jacobian[(r, c)] = acc / nf;
            }
            let mut b_acc = 0.0_f64;
            for i in 0..n {
                b_acc += a_hat[(i, r)] * y_tilde[i];
            }
            rhs[r] = b_acc / nf;
        }

        let j_inv = invert_jacobian(jacobian.as_ref(), "OrthoIv")?;
        let mut theta = vec![0.0_f64; p_param];
        for r in 0..p_param {
            let mut acc = 0.0_f64;
            for c in 0..p_param {
                acc += -j_inv[(r, c)] * rhs[c];
            }
            theta[r] = acc;
        }

        let mut psi = vec![vec![0.0_f64; n]; p_param];
        for i in 0..n {
            let mut a_dot_theta = 0.0_f64;
            for c in 0..p_param {
                a_dot_theta += a_mat[(i, c)] * theta[c];
            }
            let resid = y_tilde[i] - a_dot_theta;
            for r in 0..p_param {
                psi[r][i] = a_hat[(i, r)] * resid;
            }
        }
        let contribs = contributions_from_psi(&psi, j_inv.as_ref());

        let mut labels = Vec::with_capacity(p_param);
        for f in 0..p_phi {
            let fname = if config.fit_intercept {
                if f == 0 {
                    "intercept".to_owned()
                } else {
                    format!("x{}", f - 1)
                }
            } else {
                format!("x{f}")
            };
            for k in 0..d_t {
                if d_t == 1 {
                    labels.push(fname.clone());
                } else {
                    labels.push(format!("{fname}:t{k}"));
                }
            }
        }

        let result = assemble_dml_ext_result(
            "ortho_iv",
            labels,
            theta,
            psi,
            jacobian,
            contribs,
            config.clusters.as_deref(),
            n,
            config.alpha,
        )?;

        Ok(OrthoIvResult {
            result,
            n_het_features: p_x,
            n_treatments: d_t,
            fit_intercept: config.fit_intercept,
        })
    }
}

// ============================================================================
// 7. DynamicDml — Sequential Multi-Period Orthogonalization (Lewis & Syrgkanis 2021)
// ============================================================================

/// Configuration for [`DynamicDml`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicDmlConfig {
    /// Include an intercept in the initial-state feature map $\phi(X_{u,0})$ (default `true`).
    pub fit_intercept: bool,
    /// Number of unit-grouped cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for DynamicDmlConfig {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            n_folds: 5,
            alpha: 0.05,
            seed: 42,
        }
    }
}

impl DynamicDmlConfig {
    /// Create a fluent [`DynamicDmlConfigBuilder`].
    #[must_use]
    pub fn builder() -> DynamicDmlConfigBuilder {
        DynamicDmlConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "DynamicDmlConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        validate_alpha("DynamicDmlConfig", self.alpha)
    }
}

/// Fluent [`ConfigBuilder`] for [`DynamicDmlConfig`].
#[derive(Debug, Clone, Default)]
pub struct DynamicDmlConfigBuilder {
    config: DynamicDmlConfig,
}

impl DynamicDmlConfigBuilder {
    /// Include or omit intercept in $\phi(X_{u,0})$.
    #[must_use]
    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.config.fit_intercept = fit_intercept;
        self
    }

    /// Set number of unit-grouped cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set significance level $\alpha \in (0, 1)$.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for DynamicDmlConfigBuilder {
    type Config = DynamicDmlConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Fitted [`DynamicDml`] multi-period dynamic treatment effect result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicDmlResult {
    /// Joint parameter result across periods $t = 0, \dots, T-1$ aligned to $N_g$ units.
    pub result: DmlExtResult,
    /// Number of periods $T$.
    pub n_periods: usize,
    /// Number of treatments per period $d_t$.
    pub n_treatments: usize,
    /// Number of initial-period covariates $p_0$.
    pub n_x0_features: usize,
    /// Whether an intercept was prepended to $\phi(X_{u,0})$.
    pub fit_intercept: bool,
}

impl DynamicDmlResult {
    /// Predict dynamic treatment effect at period `period` ($0 \le t < T$) given initial covariates `x0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on out-of-range period or column mismatch.
    pub fn period_effect(&self, period: usize, x0: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if period >= self.n_periods {
            return Err(SoError::InvalidInput(format!(
                "DynamicDmlResult::period_effect: period {period} >= n_periods {}",
                self.n_periods
            )));
        }
        if x0.ncols() != self.n_x0_features {
            return Err(SoError::DimensionMismatch {
                context: "DynamicDmlResult::period_effect x0 columns".to_owned(),
                expected: self.n_x0_features,
                actual: x0.ncols(),
            });
        }
        validate_finite_mat("DynamicDmlResult::period_effect x0", x0)?;
        let p_phi = self.n_x0_features + usize::from(self.fit_intercept);
        let block = p_phi * self.n_treatments;
        let offset = period * block;
        let n_new = x0.nrows();
        Ok(Mat::from_fn(n_new, self.n_treatments, |i, k| {
            let mut acc = 0.0_f64;
            for f in 0..p_phi {
                let phi_v = if self.fit_intercept {
                    if f == 0 { 1.0 } else { x0[(i, f - 1)] }
                } else {
                    x0[(i, f)]
                };
                acc += phi_v * self.result.coef[offset + f * self.n_treatments + k];
            }
            acc
        }))
    }

    /// Convert coordinate `0` into an AutoInfer 2.0 [`Estimate`] aligned to the $N_g$-unit [`Sample`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate`].
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.result.to_estimate(sample)
    }

    /// Convert coordinate `index` into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_at`].
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        self.result.to_estimate_at(sample, index)
    }

    /// Convert all period parameters into a joint AutoInfer 2.0 [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Propagates [`DmlExtResult::to_estimate_vec`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        self.result.to_estimate_vec(sample)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.result.summary()
    }
}

/// Multi-period sequential orthogonalization Dynamic DML estimator (Lewis & Syrgkanis 2021).
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicDml;

impl DynamicDml {
    /// Create a fluent [`DynamicDmlConfigBuilder`].
    #[must_use]
    pub fn builder() -> DynamicDmlConfigBuilder {
        DynamicDmlConfigBuilder::default()
    }

    /// Fit [`DynamicDml`] on a balanced $N_g$-unit $\times T$-period trajectory panel.
    ///
    /// - `y_final`: terminal outcome $Y_{u, T-1}$ (length $N_g$)
    /// - `t_seq`: slice of $T$ matrices $T_{u, t}$ (each $N_g \times d_t$)
    /// - `x_seq`: slice of $T$ matrices $X_{u, t}$ (each $N_g \times p_t$, with $p_0 \ge 1$)
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty periods, mismatched dimensions, or singular block Jacobian.
    pub fn fit(
        y_final: &[f64],
        t_seq: &[MatRef<'_, f64>],
        x_seq: &[MatRef<'_, f64>],
        ml_y: &dyn RegressorFactory,
        ml_t: &dyn RegressorFactory,
        config: &DynamicDmlConfig,
    ) -> SoResult<DynamicDmlResult> {
        config.validate()?;
        let n_units = y_final.len();
        let n_periods = t_seq.len();
        if n_units < config.n_folds * 2 {
            return Err(SoError::InsufficientObservations {
                context: "DynamicDml::fit units".to_owned(),
                required: config.n_folds * 2,
                actual: n_units,
            });
        }
        if n_periods == 0 || x_seq.len() != n_periods {
            return Err(SoError::DimensionMismatch {
                context: "DynamicDml::fit t_seq/x_seq periods".to_owned(),
                expected: n_periods,
                actual: x_seq.len(),
            });
        }
        validate_finite_slice("DynamicDml::fit y_final", y_final)?;
        let d_t = t_seq[0].ncols();
        let p_x0 = x_seq[0].ncols();
        if d_t == 0 || p_x0 == 0 {
            return Err(SoError::InvalidInput(
                "DynamicDml::fit requires non-empty treatment and initial-state matrices"
                    .to_owned(),
            ));
        }
        for (period, (&tm, &xm)) in t_seq.iter().zip(x_seq.iter()).enumerate() {
            if tm.nrows() != n_units || tm.ncols() != d_t {
                return Err(SoError::DimensionMismatch {
                    context: format!("DynamicDml::fit t_seq[{period}]"),
                    expected: n_units,
                    actual: tm.nrows(),
                });
            }
            if xm.nrows() != n_units || xm.ncols() == 0 {
                return Err(SoError::DimensionMismatch {
                    context: format!("DynamicDml::fit x_seq[{period}]"),
                    expected: n_units,
                    actual: xm.nrows(),
                });
            }
            validate_finite_mat(&format!("DynamicDml::fit t_seq[{period}]"), tm)?;
            validate_finite_mat(&format!("DynamicDml::fit x_seq[{period}]"), xm)?;
        }

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(n_units, config.n_folds, None, None, &mut rng)?;

        let p_phi = p_x0 + usize::from(config.fit_intercept);
        let block = p_phi * d_t;
        let total_dim = n_periods * block;

        // Build histories H_t = [X_0, ..., X_t, T_0, ..., T_{t-1}] and cross-fit residuals.
        let mut y_tilde: Vec<Vec<f64>> = Vec::with_capacity(n_periods);
        // a_mats[t][j] for j >= t is N_g x block matrix of A_{u, j}^{(t)} = phi(X_{u,0}) \otimes T_tilde_{u,j}^{(t)}.
        let mut a_mats: Vec<Vec<Option<Mat<f64>>>> =
            (0..n_periods).map(|_| vec![None; n_periods]).collect();

        for (t, a_row) in a_mats.iter_mut().enumerate() {
            let mut h_t = Mat::from_fn(n_units, x_seq[0].ncols(), |u, c| x_seq[0][(u, c)]);
            for xm in x_seq.iter().take(t + 1).skip(1) {
                h_t = hstack_mats(h_t.as_ref(), *xm)?;
            }
            for tm in t_seq.iter().take(t) {
                h_t = hstack_mats(h_t.as_ref(), *tm)?;
            }

            let q_t = cross_fit_regressor(
                h_t.as_ref(),
                y_final,
                &folds,
                ml_y,
                config.seed.wrapping_add(1000 * (t as u64 + 1)),
            )?;
            y_tilde.push(
                y_final
                    .iter()
                    .zip(q_t.iter())
                    .map(|(&yi, &qi)| yi - qi)
                    .collect(),
            );

            for (j, tm) in t_seq.iter().enumerate().skip(t) {
                let mut t_res_cols = Vec::with_capacity(d_t);
                for k in 0..d_t {
                    let tj_k: Vec<f64> = (0..n_units).map(|u| tm[(u, k)]).collect();
                    let f_jk = cross_fit_regressor(
                        h_t.as_ref(),
                        &tj_k,
                        &folds,
                        ml_t,
                        config
                            .seed
                            .wrapping_add(1000 * (t as u64 + 1) + 50 * (j as u64) + k as u64 + 1),
                    )?;
                    t_res_cols.push(
                        tj_k.iter()
                            .zip(f_jk.iter())
                            .map(|(&a, &b)| a - b)
                            .collect::<Vec<_>>(),
                    );
                }
                let a_tj = Mat::from_fn(n_units, block, |u, col| {
                    let f = col / d_t;
                    let k = col % d_t;
                    let phi_v = if config.fit_intercept {
                        if f == 0 { 1.0 } else { x_seq[0][(u, f - 1)] }
                    } else {
                        x_seq[0][(u, f)]
                    };
                    phi_v * t_res_cols[k][u]
                });
                a_row[j] = Some(a_tj);
            }
        }

        // Backward dynamic estimation loop t = T-1 down to 0.
        let mut theta_blocks: Vec<Vec<f64>> = vec![vec![0.0_f64; block]; n_periods];
        for t in (0..n_periods).rev() {
            let mut y_adj = y_tilde[t].clone();
            for j in (t + 1)..n_periods {
                if let Some(ref a_tj) = a_mats[t][j] {
                    for (u, y_slot) in y_adj.iter_mut().enumerate() {
                        let mut dot = 0.0_f64;
                        for c in 0..block {
                            dot += a_tj[(u, c)] * theta_blocks[j][c];
                        }
                        *y_slot -= dot;
                    }
                }
            }
            let Some(ref a_tt) = a_mats[t][t] else {
                return Err(SoError::InvalidInput(
                    "DynamicDml internal error: missing diagonal block".to_owned(),
                ));
            };
            let qr = ColPivQrSolver::factor(a_tt.as_ref(), None)?;
            if qr.rank() < block {
                return Err(SoError::SingularMatrix(format!(
                    "DynamicDml: period {t} orthogonalized treatment design is rank-deficient (rank={} < {block})",
                    qr.rank()
                )));
            }
            theta_blocks[t] = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_adj))?.as_ref());
        }

        // Assemble joint block upper-triangular Jacobian and unit scores.
        let ngf = n_units as f64;
        let mut jacobian = Mat::<f64>::zeros(total_dim, total_dim);
        for t in 0..n_periods {
            let Some(ref a_tt) = a_mats[t][t] else {
                continue;
            };
            for j in t..n_periods {
                let Some(ref a_tj) = a_mats[t][j] else {
                    continue;
                };
                for r in 0..block {
                    for c in 0..block {
                        let mut acc = 0.0_f64;
                        for u in 0..n_units {
                            acc += -a_tt[(u, r)] * a_tj[(u, c)];
                        }
                        jacobian[(t * block + r, j * block + c)] = acc / ngf;
                    }
                }
            }
        }

        let j_inv = invert_jacobian(jacobian.as_ref(), "DynamicDml")?;
        let mut psi = vec![vec![0.0_f64; n_units]; total_dim];
        for t in 0..n_periods {
            let Some(ref a_tt) = a_mats[t][t] else {
                continue;
            };
            for u in 0..n_units {
                let mut pred = 0.0_f64;
                for j in t..n_periods {
                    if let Some(ref a_tj) = a_mats[t][j] {
                        for c in 0..block {
                            pred += a_tj[(u, c)] * theta_blocks[j][c];
                        }
                    }
                }
                let resid = y_tilde[t][u] - pred;
                for r in 0..block {
                    psi[t * block + r][u] = a_tt[(u, r)] * resid;
                }
            }
        }
        let contribs = contributions_from_psi(&psi, j_inv.as_ref());

        let mut theta_flat = Vec::with_capacity(total_dim);
        let mut labels = Vec::with_capacity(total_dim);
        for (t, tb) in theta_blocks.iter().enumerate() {
            theta_flat.extend_from_slice(tb);
            for f in 0..p_phi {
                let fname = if config.fit_intercept {
                    if f == 0 {
                        "intercept".to_owned()
                    } else {
                        format!("x0_{}", f - 1)
                    }
                } else {
                    format!("x0_{f}")
                };
                for k in 0..d_t {
                    if d_t == 1 {
                        labels.push(format!("t{t}:{fname}"));
                    } else {
                        labels.push(format!("t{t}:{fname}:d{k}"));
                    }
                }
            }
        }

        let result = assemble_dml_ext_result(
            "dynamic_dml",
            labels,
            theta_flat,
            psi,
            jacobian,
            contribs,
            None,
            n_units * n_periods,
            config.alpha,
        )?;

        Ok(DynamicDmlResult {
            result,
            n_periods,
            n_treatments: d_t,
            n_x0_features: p_x0,
            fit_intercept: config.fit_intercept,
        })
    }
}

// ============================================================================
// 8. RScorer — Nie & Wager (2021) R-Loss CATE Scoring & Ensembling
// ============================================================================

/// Configuration for [`RScorer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RScorerConfig {
    /// Number of cross-fitting folds $K \ge 2$ (default `5`).
    pub n_folds: usize,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for RScorerConfig {
    fn default() -> Self {
        Self {
            n_folds: 5,
            seed: 42,
        }
    }
}

impl RScorerConfig {
    /// Create a fluent [`RScorerConfigBuilder`].
    #[must_use]
    pub fn builder() -> RScorerConfigBuilder {
        RScorerConfigBuilder::default()
    }

    fn validate(&self) -> SoResult<()> {
        if self.n_folds < 2 {
            return Err(SoError::InvalidInput(format!(
                "RScorerConfig::n_folds must be >= 2, got {}",
                self.n_folds
            )));
        }
        Ok(())
    }
}

/// Fluent [`ConfigBuilder`] for [`RScorerConfig`].
#[derive(Debug, Clone, Default)]
pub struct RScorerConfigBuilder {
    config: RScorerConfig,
}

impl RScorerConfigBuilder {
    /// Set number of cross-fitting folds.
    #[must_use]
    pub fn with_n_folds(mut self, n_folds: usize) -> Self {
        self.config.n_folds = n_folds;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for RScorerConfigBuilder {
    type Config = RScorerConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Fitted R-loss model-selection and ensembling result from [`RScorer::score`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RScorerResult {
    /// Candidate model names (length $M$).
    pub names: Vec<String>,
    /// R-scores $R_m = 1 - \hat{L}_m / \hat{L}_{\text{base}}$ (higher is better; constant CATE = `0.0`).
    pub scores: Vec<f64>,
    /// Mean R-loss $\hat{L}_m$ per candidate.
    pub losses: Vec<f64>,
    /// Constant-CATE baseline loss $\hat{L}_{\text{base}}$.
    pub baseline_loss: f64,
    /// Constant-CATE baseline estimate $\hat{\tau}_{\text{base}} \in \mathbb{R}^{d_t}$.
    pub baseline_tau: Vec<f64>,
    /// Asymptotic standard errors of $R_m$ (length $M$).
    pub std_errors: Vec<f64>,
    /// Exact AutoInfer 2.0 signed unit contributions $c_{i,m}^{(R)}$ (shape `M x n`).
    pub unit_contributions: Vec<Vec<f64>>,
    /// Index of the highest-scoring candidate (`argmax_m scores[m]`).
    pub best_index: usize,
    /// Sample size $n$.
    pub n_obs: usize,
}

impl RScorerResult {
    /// Paired standard error $\widehat{\mathrm{SE}}(R_{m_1} - R_{m_2}) = \|c_{\cdot, m_1}^{(R)} - c_{\cdot, m_2}^{(R)}\|_2$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if either index is out of bounds.
    pub fn paired_diff_se(&self, m1: usize, m2: usize) -> SoResult<f64> {
        if m1 >= self.scores.len() || m2 >= self.scores.len() {
            return Err(SoError::InvalidInput(format!(
                "RScorerResult::paired_diff_se: indices ({m1}, {m2}) out of bounds for {} candidate(s)",
                self.scores.len()
            )));
        }
        let diff: Vec<f64> = self.unit_contributions[m1]
            .iter()
            .zip(self.unit_contributions[m2].iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Ok(l2_norm(&diff))
    }

    /// Compute softmax ensemble weights $w_m \propto \exp(\eta R_m)$ for temperature/sharpness $\eta > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `eta <= 0` or non-finite.
    pub fn softmax_weights(&self, eta: f64) -> SoResult<Vec<f64>> {
        validate_positive("RScorerResult::softmax_weights eta", eta)?;
        let max_r = self
            .scores
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let unnorm: Vec<f64> = self
            .scores
            .iter()
            .map(|&r| (eta * (r - max_r)).clamp(-500.0, 0.0).exp())
            .collect();
        let sum: f64 = unnorm.iter().sum();
        Ok(unnorm.into_iter().map(|v| v / sum).collect())
    }

    /// Convert candidate `index`'s R-score into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `index` is out of bounds or `sample` mismatches `n_obs`.
    pub fn to_estimate_at(&self, sample: &Sample, index: usize) -> SoResult<Estimate> {
        if index >= self.scores.len() {
            return Err(SoError::InvalidInput(format!(
                "RScorerResult::to_estimate_at: index {index} out of bounds for {}",
                self.scores.len()
            )));
        }
        let rows = sample.rows();
        let stage = StageIdentity::new();
        Estimate::from_stage_contributions_two_part(
            &rows,
            &stage,
            "r_scorer",
            self.scores[index],
            0.0,
            0.0,
            &self.unit_contributions[index],
            &self.names[index],
        )
    }

    /// Convert candidate `0`'s R-score into an AutoInfer 2.0 [`Estimate`].
    ///
    /// # Errors
    ///
    /// Propagates [`Self::to_estimate_at`].
    pub fn to_estimate(&self, sample: &Sample) -> SoResult<Estimate> {
        self.to_estimate_at(sample, 0)
    }

    /// Convert all candidate R-scores into a joint AutoInfer 2.0 [`EstimateVec`] sharing one
    /// [`StageIdentity`] token.
    ///
    /// # Errors
    ///
    /// Propagates [`Estimate::from_stage_contributions_two_part`] and [`EstimateVec::new`].
    pub fn to_estimate_vec(&self, sample: &Sample) -> SoResult<EstimateVec> {
        let rows = sample.rows();
        let stage = StageIdentity::new();
        let mut ests = Vec::with_capacity(self.scores.len());
        for m in 0..self.scores.len() {
            ests.push(Estimate::from_stage_contributions_two_part(
                &rows,
                &stage,
                "r_scorer",
                self.scores[m],
                0.0,
                0.0,
                &self.unit_contributions[m],
                &self.names[m],
            )?);
        }
        EstimateVec::new(ests)
    }

    /// Format a human-readable summary table.
    #[must_use]
    pub fn summary(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for RScorerResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "=== RScorer (n_obs={}, baseline_loss={:.6}, best={}) ===",
            self.n_obs, self.baseline_loss, self.names[self.best_index]
        )?;
        writeln!(
            f,
            "{:<24} {:>12} {:>12} {:>12}",
            "model", "r_score", "r_loss", "std_err"
        )?;
        for m in 0..self.scores.len() {
            writeln!(
                f,
                "{:<24} {:>12.6} {:>12.6} {:>12.6}",
                self.names[m], self.scores[m], self.losses[m], self.std_errors[m]
            )?;
        }
        Ok(())
    }
}

/// Nie & Wager (2021) R-loss CATE validation scorer and model selector (`EconML` `RScorer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RScorer {
    /// Cross-fitted outcome residuals $\tilde{Y}_i = Y_i - \hat{m}(X_i)$.
    pub y_tilde: Vec<f64>,
    /// Cross-fitted treatment residuals $\tilde{T}_i = T_i - \hat{e}(X_i)$ (shape $n \times d_t$).
    #[serde(with = "serde_mat")]
    pub t_tilde: Mat<f64>,
    /// Constant-CATE baseline estimate $\hat{\tau}_{\text{base}} \in \mathbb{R}^{d_t}$.
    pub baseline_tau: Vec<f64>,
    /// Per-observation baseline squared residuals $\ell_{\text{base}, i}$.
    pub baseline_losses: Vec<f64>,
    /// Mean baseline R-loss $\hat{L}_{\text{base}}$.
    pub baseline_loss: f64,
}

impl RScorer {
    /// Create a fluent [`RScorerConfigBuilder`].
    #[must_use]
    pub fn builder() -> RScorerConfigBuilder {
        RScorerConfigBuilder::default()
    }

    /// Fit [`RScorer`] by cross-fitting outcome and treatment nuisance residuals on `(y, t, x)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, rank-deficient residualized treatments, or zero baseline loss.
    pub fn fit(
        y: &[f64],
        t: MatRef<'_, f64>,
        x: MatRef<'_, f64>,
        ml_y: &dyn RegressorFactory,
        ml_t: &dyn RegressorFactory,
        config: &RScorerConfig,
    ) -> SoResult<Self> {
        config.validate()?;
        let (n, _) = validate_x_and_y("RScorer::fit", x, y)?;
        let d_t = t.ncols();
        if t.nrows() != n || d_t == 0 {
            return Err(SoError::DimensionMismatch {
                context: "RScorer::fit t".to_owned(),
                expected: n,
                actual: t.nrows(),
            });
        }
        validate_finite_mat("RScorer::fit t", t)?;

        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(n, config.n_folds, None, None, &mut rng)?;

        let m_hat = cross_fit_regressor(x, y, &folds, ml_y, config.seed.wrapping_add(1))?;
        let y_tilde: Vec<f64> = y
            .iter()
            .zip(m_hat.iter())
            .map(|(&yi, &mi)| yi - mi)
            .collect();

        let mut t_res = Mat::<f64>::zeros(n, d_t);
        for k in 0..d_t {
            let tk: Vec<f64> = (0..n).map(|i| t[(i, k)]).collect();
            let ek = cross_fit_regressor(
                x,
                &tk,
                &folds,
                ml_t,
                config.seed.wrapping_add(10 + k as u64),
            )?;
            for i in 0..n {
                t_res[(i, k)] = tk[i] - ek[i];
            }
        }

        let qr = ColPivQrSolver::factor(t_res.as_ref(), None)?;
        if qr.rank() < d_t {
            return Err(SoError::SingularMatrix(
                "RScorer::fit: residualized treatment matrix is rank-deficient".to_owned(),
            ));
        }
        let baseline_tau = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_tilde))?.as_ref());
        let mut baseline_losses = Vec::with_capacity(n);
        for (i, &yi) in y_tilde.iter().enumerate() {
            let mut pred = 0.0_f64;
            for k in 0..d_t {
                pred += t_res[(i, k)] * baseline_tau[k];
            }
            let r = yi - pred;
            baseline_losses.push(r * r);
        }
        let baseline_loss = baseline_losses.iter().sum::<f64>() / (n as f64);
        if !baseline_loss.is_finite() || baseline_loss <= 1e-15 {
            return Err(SoError::NumericalInstability(format!(
                "RScorer::fit: baseline R-loss ({baseline_loss:.3e}) is zero or non-finite"
            )));
        }

        Ok(Self {
            y_tilde,
            t_tilde: t_res,
            baseline_tau,
            baseline_losses,
            baseline_loss,
        })
    }

    /// Score one or more candidate CATE prediction matrices (`n x d_t` each), computing
    /// $R_m = 1 - \hat{L}_m / \hat{L}_{\text{base}}$ and exact influence contributions.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on empty candidate list, name/matrix length mismatch, or shape mismatch.
    pub fn score(
        &self,
        names: &[&str],
        candidate_cates: &[MatRef<'_, f64>],
    ) -> SoResult<RScorerResult> {
        if names.is_empty() {
            return Err(SoError::InvalidInput(
                "RScorer::score requires at least one candidate model".to_owned(),
            ));
        }
        validate_vec_len(
            "RScorer::score candidate_cates",
            candidate_cates.len(),
            names.len(),
        )?;
        let n = self.y_tilde.len();
        let d_t = self.t_tilde.ncols();
        let nf = n as f64;
        let l_base = self.baseline_loss;

        let mut scores = Vec::with_capacity(names.len());
        let mut losses = Vec::with_capacity(names.len());
        let mut std_errors = Vec::with_capacity(names.len());
        let mut unit_contributions = Vec::with_capacity(names.len());

        for (idx, &cate) in candidate_cates.iter().enumerate() {
            if cate.nrows() != n || cate.ncols() != d_t {
                return Err(SoError::DimensionMismatch {
                    context: format!("RScorer::score candidate[{idx}]"),
                    expected: n,
                    actual: cate.nrows(),
                });
            }
            validate_finite_mat(&format!("RScorer::score candidate[{idx}]"), cate)?;
            let mut l_vec = Vec::with_capacity(n);
            for i in 0..n {
                let mut pred = 0.0_f64;
                for k in 0..d_t {
                    pred += self.t_tilde[(i, k)] * cate[(i, k)];
                }
                let r = self.y_tilde[i] - pred;
                l_vec.push(r * r);
            }
            let l_m = l_vec.iter().sum::<f64>() / nf;
            let r_m = 1.0 - l_m / l_base;
            let ratio = l_m / l_base;
            let scale = 1.0 / (nf * l_base);
            let c_m: Vec<f64> = (0..n)
                .map(|i| scale * (-(l_vec[i] - l_m) + ratio * (self.baseline_losses[i] - l_base)))
                .collect();
            let se_m = l2_norm(&c_m);

            scores.push(r_m);
            losses.push(l_m);
            std_errors.push(se_m);
            unit_contributions.push(c_m);
        }

        let mut best_index = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (m, &sc) in scores.iter().enumerate() {
            if sc > best_score {
                best_score = sc;
                best_index = m;
            }
        }

        Ok(RScorerResult {
            names: names.iter().map(|&s| s.to_owned()).collect(),
            scores,
            losses,
            baseline_loss: l_base,
            baseline_tau: self.baseline_tau.clone(),
            std_errors,
            unit_contributions,
            best_index,
            n_obs: n,
        })
    }

    /// Convenience wrapper scoring a single scalar-treatment CATE slice of length `n`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `self.t_tilde.ncols() != 1` or [`Self::score`] fails.
    pub fn score_single(&self, name: &str, cate: &[f64]) -> SoResult<RScorerResult> {
        if self.t_tilde.ncols() != 1 {
            return Err(SoError::InvalidInput(format!(
                "RScorer::score_single requires d_t == 1, got {}",
                self.t_tilde.ncols()
            )));
        }
        validate_vec_len("RScorer::score_single cate", cate.len(), self.y_tilde.len())?;
        let mat = Mat::from_fn(cate.len(), 1, |i, _| cate[i]);
        self.score(&[name], &[mat.as_ref()])
    }
}
