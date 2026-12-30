//! Multi-dimensional joint first-order inference ([`EstimateVec`], [`JointVcovReport`],
//! [`JointWaldResult`], [`SimultaneousCiConfig`], [`SimultaneousCiBuilder`], and
//! [`SimultaneousCiResult`]).
//!
//! Composes $k \ge 1$ [`Estimate`] handles sharing one nominal root [`crate::Sample`] into
//! exact $k \times k$ sandwich covariance matrices (`HC0`, `CR0`, `TwoWayCluster`, `HAC`,
//! `DriscollKraay`), joint Wald $\chi^2_k$ tests, arbitrary linear contrasts, and
//! deterministic multiplier simultaneous sup-$t$ confidence bands (including rank-deficient
//! PSD correlation structures such as multi-point prediction curves or all-pairwise contrasts).

use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
use std::fmt;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};
use so_core::{
    CoefficientRow, ConfInt, ConfigBuilder, FitDiagnostics, HacKernel, PostEstimable, SoError,
    SoResult, SoRng, TabularFit, VcovKind, WeightKind, validate_finite_slice,
};
use so_linalg::{
    CholeskySolver, Mat, MatRef, Par, SvdSolver, SymEigSolver, accurate_mean, col_ref_from_slice,
    col_to_vec, compensated_dot, dd_add_with_err, exact_pow2_scale, gram_xtx,
    group_sum_slice_coded_into, l2_norm, mat_ref_col_major, mat_to_row_major, neumaier_sum,
    pow2_exponent, scale_by_pow2_exp, symmetrize, two_prod, validate_finite_mat,
};
use so_special::{NeumaierSum, erfc, gammaincc, lgamma, log_norm_sf};

use crate::estimate::{Estimate, EstimateInner, LeafRecord, merge_denominators, merge_leaves};
use crate::infer::{
    DenominatorCheck, HacBandwidth, HacSpec, Inference, InferenceRequest, InferenceStatus,
    InferenceVcov, TwoWayPsdPolicy, evaluate_denominators_slice, validate_alpha_z_crit,
    validate_request,
};
use crate::post::HypothesisTarget;
use crate::reduce::{
    ClusterScratch, fixed_hac_bandwidth_and_lag, floor_cap_lag, hac_kernel_weight,
    validate_design_leaves, validate_hac_design_sample,
};
use crate::sample::SampleInner;
use crate::support::Support;

const TAG_SUP_T: u64 = 0x534F_5355_5054_0001;
const MIN_SUP_T_DRAWS: usize = 100;

struct EstimateVecInner {
    sample: Arc<SampleInner>,
    estimates: Vec<Estimate>,
    values: Vec<f64>,
    names: Vec<String>,
    union_support: Support,
    leaves: Arc<[LeafRecord]>,
    denominators: Arc<[Arc<EstimateInner>]>,
    hc0_vcov: OnceLock<SoResult<Mat<f64>>>,
    hc0_se: OnceLock<Vec<f64>>,
}

/// Ordered vector of $k \ge 1$ composable [`Estimate`] quantities sharing one nominal
/// root [`crate::Sample`], supporting exact $k \times k$ joint variance-covariance
/// estimation, joint Wald $\chi^2_k$ tests, linear contrasts, and simultaneous sup-$t$
/// confidence bands.
///
/// Cloning is $O(1)$ (`Arc` handle).
#[derive(Clone)]
pub struct EstimateVec {
    inner: Arc<EstimateVecInner>,
}

impl fmt::Debug for EstimateVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EstimateVec")
            .field("len", &self.len())
            .field("names", &self.names())
            .field("n_root", &self.n_root())
            .field("support_len", &self.support_len())
            .finish()
    }
}

/// Detailed result of [`EstimateVec::vcov_with_policy`], pairing the $k \times k$ covariance
/// matrix with two-way PSD projection diagnostics and resolved HAC bandwidth metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct JointVcovReport {
    /// Symmetric $k \times k$ variance-covariance matrix.
    pub vcov: Mat<f64>,
    /// Requested variance design (`Hc0`, `Cr0`, `TwoWayCluster`, `Hac`, or `DriscollKraay`).
    pub vcov_kind: InferenceVcov,
    /// Two-way cluster PSD policy applied.
    pub psd_policy: TwoWayPsdPolicy,
    /// `true` iff raw two-way CGM covariance had $\lambda_{\min} < -\tau_{\text{psd}}$.
    pub was_non_psd: bool,
    /// `true` iff spectral zero-floor clipping was applied to a genuinely non-PSD CGM matrix.
    pub was_psd_clipped: bool,
    /// Minimum raw eigenvalue of the unclipped CGM matrix (when `vcov_kind == TwoWayCluster`).
    pub min_raw_eigenvalue: Option<f64>,
    /// Resolved continuous kernel bandwidth $b$ (when `vcov_kind` is `Hac` or `DriscollKraay`).
    pub resolved_hac_bandwidth: Option<f64>,
    /// Resolved maximum lag $\ell_{\max}$ summed (when `vcov_kind` is `Hac` or `DriscollKraay`).
    pub resolved_hac_max_lag: Option<usize>,
    /// Actionable numerical or PSD diagnostic notes.
    pub diagnostics: Vec<String>,
}

/// Result of a joint asymptotic $\chi^2_k$ Wald test ([`EstimateVec::joint_wald`]).
#[derive(Debug, Clone, PartialEq)]
pub struct JointWaldResult {
    /// Joint Wald statistic $W = (\hat{\theta} - \theta_0)^\top \hat{V}^{-1} (\hat{\theta} - \theta_0)$
    /// when `status == InferenceStatus::Ok`.
    pub statistic: Option<f64>,
    /// Degrees of freedom $k$.
    pub df: usize,
    /// Upper-tail $\chi^2_k$ p-value when `status == Ok` and representable without underflow.
    pub p_value: Option<f64>,
    /// Natural logarithm of the upper-tail $\chi^2_k$ p-value (retained even on `p_value` underflow).
    pub log_p_value: Option<f64>,
    /// `true` if `p_value` underflowed to `0.0` in `f64` for a positive finite `statistic`.
    pub p_value_underflow: bool,
    /// Point estimates $\hat{\theta} \in \mathbb{R}^k$.
    pub estimates: Vec<f64>,
    /// Tested null vector $\theta_0 \in \mathbb{R}^k$.
    pub null: Vec<f64>,
    /// Coordinate standard errors $\sqrt{\hat{V}_{jj}}$ when `status == Ok`.
    pub std_errors: Option<Vec<f64>>,
    /// $k \times k$ covariance matrix $\hat{V}$ when `status == Ok`.
    pub vcov_mat: Option<Mat<f64>>,
    /// Regularity / denominator stability status.
    pub status: InferenceStatus,
    /// Requested significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Requested variance design.
    pub vcov: InferenceVcov,
    /// Per-denominator stability checks evaluated across all merged random denominators.
    pub denominator_checks: Vec<DenominatorCheck>,
    /// Actionable diagnostic notes.
    pub diagnostics: Vec<String>,
}

/// Configuration for deterministic multiplier simultaneous sup-$t$ confidence bands
/// ([`EstimateVec::simultaneous_ci_with_config`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SimultaneousCiConfig {
    /// Variance design (`Hc0`, `Cr0`, `TwoWayCluster`, `Hac`, or `DriscollKraay`).
    pub vcov: InferenceVcov,
    /// PSD handling policy for [`InferenceVcov::TwoWayCluster`].
    pub psd_policy: TwoWayPsdPolicy,
    /// Family-wise significance level $\alpha \in (0, 1)$ (default `0.05`).
    pub alpha: f64,
    /// Scalar null value $h_0$ for single-step max-$|t|$ FWER-adjusted p-values (default `0.0`).
    pub null: f64,
    /// Number of Gaussian multiplier draws $B \ge 100$ (default `10_000`).
    pub n_draws: usize,
    /// Deterministic 64-bit RNG seed (default `42`).
    pub seed: u64,
}

impl Default for SimultaneousCiConfig {
    fn default() -> Self {
        Self {
            vcov: InferenceVcov::Hc0,
            psd_policy: TwoWayPsdPolicy::ClipZero,
            alpha: 0.05,
            null: 0.0,
            n_draws: 10_000,
            seed: 42,
        }
    }
}

impl SimultaneousCiConfig {
    /// Start a fluent [`SimultaneousCiBuilder`] initialized with defaults.
    #[inline]
    #[must_use]
    pub fn builder() -> SimultaneousCiBuilder {
        SimultaneousCiBuilder::default()
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `alpha`, `null`,
    /// or `n_draws` are invalid.
    pub fn validate(&self) -> SoResult<()> {
        let _ = validate_alpha_z_crit(self.alpha)?;
        if !self.null.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "null".to_owned(),
                index: 0,
            });
        }
        if self.n_draws < MIN_SUP_T_DRAWS {
            return Err(SoError::InvalidInput(format!(
                "SimultaneousCiConfig::n_draws must be >= {MIN_SUP_T_DRAWS}, got {}",
                self.n_draws
            )));
        }
        Ok(())
    }
}

/// Fluent builder for [`SimultaneousCiConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SimultaneousCiBuilder {
    config: SimultaneousCiConfig,
}

impl SimultaneousCiBuilder {
    /// Set the variance design.
    #[inline]
    #[must_use]
    pub const fn with_vcov(mut self, vcov: InferenceVcov) -> Self {
        self.config.vcov = vcov;
        self
    }

    /// Set the two-way cluster PSD policy.
    #[inline]
    #[must_use]
    pub const fn with_psd_policy(mut self, psd_policy: TwoWayPsdPolicy) -> Self {
        self.config.psd_policy = psd_policy;
        self
    }

    /// Set the family-wise significance level $\alpha \in (0, 1)$.
    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }

    /// Set the scalar null hypothesis value $h_0$ for FWER-adjusted p-values.
    #[inline]
    #[must_use]
    pub const fn with_null(mut self, null: f64) -> Self {
        self.config.null = null;
        self
    }

    /// Set the number of multiplier draws $B \ge 100$.
    #[inline]
    #[must_use]
    pub const fn with_n_draws(mut self, n_draws: usize) -> Self {
        self.config.n_draws = n_draws;
        self
    }

    /// Set the deterministic RNG seed.
    #[inline]
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for SimultaneousCiBuilder {
    type Config = SimultaneousCiConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Result of deterministic multiplier simultaneous sup-$t$ confidence bands
/// ([`EstimateVec::simultaneous_ci`] / [`EstimateVec::simultaneous_ci_with_config`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SimultaneousCiResult {
    /// Coordinate labels (length $k$).
    pub names: Vec<String>,
    /// Point estimates $\hat{\theta} \in \mathbb{R}^k$.
    pub estimates: Vec<f64>,
    /// Coordinate standard errors $\hat{\sigma}_j$ when `status == Ok`.
    pub std_errors: Option<Vec<f64>>,
    /// Simultaneous $(1 - \alpha)$ sup-$t$ confidence bands when `status == Ok`.
    pub conf_ints: Option<Vec<ConfInt>>,
    /// Simultaneous half-widths $c_{1-\alpha}^* \hat{\sigma}_j$ when `status == Ok`.
    pub half_widths: Option<Vec<f64>>,
    /// Single-step max-$|t|$ FWER-adjusted p-values when `status == Ok`.
    pub adj_p_values: Option<Vec<f64>>,
    /// Simulated simultaneous sup-$t$ critical value $c_{1-\alpha}^*$ when `status == Ok`.
    pub crit_value: Option<f64>,
    /// Pointwise two-sided normal critical value $z_{\alpha/2}$.
    pub pointwise_crit_value: f64,
    /// Bonferroni two-sided normal critical value $z_{\alpha/(2k)}$.
    pub bonferroni_crit_value: f64,
    /// Effective numerical rank $r \le k$ of the studentized correlation matrix $\hat{R}$.
    pub correlation_rank: Option<usize>,
    /// Regularity / denominator stability status.
    pub status: InferenceStatus,
    /// Requested family-wise significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Requested variance design.
    pub vcov: InferenceVcov,
    /// Number of multiplier draws $B$.
    pub n_draws: usize,
    /// Deterministic RNG seed used.
    pub seed: u64,
    /// Per-denominator stability checks across all merged random denominators.
    pub denominator_checks: Vec<DenominatorCheck>,
    /// Actionable diagnostic notes.
    pub diagnostics: Vec<String>,
}

impl EstimateVec {
    /// Construct a validated [`EstimateVec`] from one or more [`Estimate`] handles sharing
    /// the exact same nominal root [`crate::Sample`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `estimates` is empty or any entry belongs to a
    /// different root [`crate::Sample`].
    pub fn new(estimates: Vec<Estimate>) -> SoResult<Self> {
        let Some(first) = estimates.first() else {
            return Err(SoError::InvalidInput(
                "EstimateVec::new requires at least one Estimate".to_owned(),
            ));
        };
        let root = Arc::clone(first.inner.sample_arc());
        let mut union_support = first.inner.support().clone();
        let mut leaves: Arc<[LeafRecord]> = Arc::from(first.inner.leaves().to_vec());
        let mut denominators: Arc<[Arc<EstimateInner>]> =
            Arc::from(first.inner.denominators().to_vec());

        for (idx, est) in estimates.iter().enumerate().skip(1) {
            if !Arc::ptr_eq(&root, est.inner.sample_arc()) {
                return Err(SoError::InvalidInput(format!(
                    "EstimateVec::new: estimate at index {idx} does not belong to the same root Sample"
                )));
            }
            union_support = union_support.union(est.inner.support());
            leaves = merge_leaves(&leaves, est.inner.leaves());
            denominators = merge_denominators(&denominators, est.inner.denominators(), None);
        }

        let values: Vec<f64> = estimates.iter().map(Estimate::value).collect();
        let names: Vec<String> = estimates.iter().map(|e| e.label().to_owned()).collect();

        Ok(Self {
            inner: Arc::new(EstimateVecInner {
                sample: root,
                estimates,
                values,
                names,
                union_support,
                leaves,
                denominators,
                hc0_vcov: OnceLock::new(),
                hc0_se: OnceLock::new(),
            }),
        })
    }

    /// Construct a validated [`EstimateVec`] by cloning each handle in `estimates` ($O(k)$ `Arc` clones).
    ///
    /// # Errors
    ///
    /// Returns the exact validation errors of [`EstimateVec::new`].
    pub fn from_slice(estimates: &[Estimate]) -> SoResult<Self> {
        Self::new(estimates.to_vec())
    }

    /// Return a new [`EstimateVec`] with explicit display names for each coordinate.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `names.len() != self.len()`.
    pub fn with_names(&self, names: Vec<String>) -> SoResult<Self> {
        if names.len() != self.len() {
            return Err(SoError::DimensionMismatch {
                context: "EstimateVec::with_names".to_owned(),
                expected: self.len(),
                actual: names.len(),
            });
        }
        Ok(Self {
            inner: Arc::new(EstimateVecInner {
                sample: Arc::clone(&self.inner.sample),
                estimates: self.inner.estimates.clone(),
                values: self.inner.values.clone(),
                names,
                union_support: self.inner.union_support.clone(),
                leaves: Arc::clone(&self.inner.leaves),
                denominators: Arc::clone(&self.inner.denominators),
                hc0_vcov: OnceLock::new(),
                hc0_se: OnceLock::new(),
            }),
        })
    }

    /// Number of estimates $k \ge 1$.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.estimates.len()
    }

    /// Always `false` for a valid [`EstimateVec`] ($k \ge 1$).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.estimates.is_empty()
    }

    /// Coordinate names (length $k$).
    #[inline]
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.inner.names
    }

    /// Point estimates $\hat{\theta} \in \mathbb{R}^k$.
    #[inline]
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.inner.values
    }

    /// Underlying scalar [`Estimate`] handles in order.
    #[inline]
    #[must_use]
    pub fn estimates(&self) -> &[Estimate] {
        &self.inner.estimates
    }

    /// Borrow the `index`-th [`Estimate`], if in bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&Estimate> {
        self.inner.estimates.get(index)
    }

    /// Total root sample size $N$.
    #[inline]
    #[must_use]
    pub fn n_root(&self) -> usize {
        self.inner.sample.n_units()
    }

    /// Number of active root units in the union of declared leaf supports.
    #[inline]
    #[must_use]
    pub fn support_len(&self) -> usize {
        self.inner.union_support.count()
    }

    /// Compute the exact $k \times k$ joint variance-covariance matrix under `vcov` using
    /// default [`TwoWayPsdPolicy::ClipZero`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::InsufficientObservations`], or
    /// [`SoError::NumericalInstability`] on design or numerical failures.
    pub fn vcov(&self, vcov: InferenceVcov) -> SoResult<Mat<f64>> {
        Ok(self.vcov_with_policy(vcov, TwoWayPsdPolicy::ClipZero)?.vcov)
    }

    /// Compute the $k \times k$ joint variance-covariance matrix under `vcov` with explicit
    /// [`TwoWayPsdPolicy`], returning full PSD and HAC diagnostic metadata.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::InsufficientObservations`] on design
    /// violations, or [`SoError::NumericalInstability`] on overflow, underflow, non-positive
    /// active HAC diagonal, or non-PSD two-way covariance under [`TwoWayPsdPolicy::StrictReject`].
    pub fn vcov_with_policy(
        &self,
        vcov: InferenceVcov,
        psd_policy: TwoWayPsdPolicy,
    ) -> SoResult<JointVcovReport> {
        let _ = validate_design_leaves(
            &self.inner.sample,
            &self.inner.leaves,
            &self.inner.union_support,
            vcov,
        )?;
        match vcov {
            InferenceVcov::Hc0 => self.compute_hc0_vcov(psd_policy),
            InferenceVcov::Cr0 => self.compute_cr0_vcov(psd_policy),
            InferenceVcov::TwoWayCluster => self.compute_two_way_vcov(psd_policy),
            InferenceVcov::Hac(spec) => self.compute_hac_vcov(spec, false, psd_policy),
            InferenceVcov::DriscollKraay(spec) => self.compute_hac_vcov(spec, true, psd_policy),
        }
    }

    fn compute_hc0_vcov(&self, psd_policy: TwoWayPsdPolicy) -> SoResult<JointVcovReport> {
        let k = self.len();
        let n = self.inner.sample.n_units();
        let total_len = n.checked_mul(k).ok_or_else(|| {
            SoError::NumericalInstability("EstimateVec HC0 buffer size overflow".to_owned())
        })?;
        let mut s_data = vec![0.0_f64; total_len];
        let mut exps = vec![0_i32; k];
        let mut active = vec![false; k];
        let mut any_scaled = false;

        for j in 0..k {
            let c = self.inner.estimates[j].inner.contributions();
            let dst = &mut s_data[j * n..(j + 1) * n];
            let mut max_abs = 0.0_f64;
            for &v in c {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                continue;
            }
            active[j] = true;
            if max_abs > 1e-120 && max_abs < 1e120 {
                dst.copy_from_slice(c);
            } else {
                let ej = pow2_exponent(exact_pow2_scale(max_abs));
                exps[j] = ej;
                any_scaled = true;
                for (slot, &v) in dst.iter_mut().zip(c.iter()) {
                    *slot = scale_by_pow2_exp(v, -ej);
                }
            }
        }

        let mut vcov = gram_xtx(mat_ref_col_major(&s_data, n, k)?)?;
        let sqrt_n = (n as f64).sqrt();
        let mut diag_tilde = vec![0.0_f64; k];
        for j in 0..k {
            if !active[j] {
                vcov[(j, j)] = 0.0;
                continue;
            }
            let mut tilde = vcov[(j, j)];
            if !tilde.is_finite() || tilde <= 0.0 {
                let col_j = &s_data[j * n..(j + 1) * n];
                tilde = compensated_dot(col_j, col_j)?;
            }
            diag_tilde[j] = tilde;
            let val = if any_scaled {
                scale_by_pow2_exp(tilde, exps[j].saturating_mul(2))
            } else {
                tilde
            };
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec HC0 covariance entry ({j}, {j}) overflowed"
                )));
            }
            if tilde > 0.0 && val == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec HC0 variance entry ({j}, {j}) underflowed to zero"
                )));
            }
            vcov[(j, j)] = val;
        }
        for j in 0..k {
            if !active[j] {
                for l in (j + 1)..k {
                    vcov[(j, l)] = 0.0;
                    vcov[(l, j)] = 0.0;
                }
                continue;
            }
            for l in (j + 1)..k {
                if !active[l] {
                    vcov[(j, l)] = 0.0;
                    vcov[(l, j)] = 0.0;
                    continue;
                }
                let mut tilde = vcov[(j, l)];
                let bound = (diag_tilde[j] * diag_tilde[l]).sqrt();
                let err_est = sqrt_n * bound * 8.0 * f64::EPSILON;
                if !tilde.is_finite() || err_est > 1e-12 * tilde.abs().max(bound) {
                    let col_j = &s_data[j * n..(j + 1) * n];
                    let col_l = &s_data[l * n..(l + 1) * n];
                    tilde = compensated_dot(col_j, col_l)?;
                }
                let val = if any_scaled {
                    scale_by_pow2_exp(tilde, exps[j].saturating_add(exps[l]))
                } else {
                    tilde
                };
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec HC0 covariance entry ({j}, {l}) overflowed"
                    )));
                }
                vcov[(j, l)] = val;
                vcov[(l, j)] = val;
            }
        }
        symmetrize(&mut vcov)?;

        Ok(JointVcovReport {
            vcov,
            vcov_kind: InferenceVcov::Hc0,
            psd_policy,
            was_non_psd: false,
            was_psd_clipped: false,
            min_raw_eigenvalue: None,
            resolved_hac_bandwidth: None,
            resolved_hac_max_lag: None,
            diagnostics: Vec::new(),
        })
    }

    fn compute_one_way_gram(&self, codes: &[usize], g: usize, label: &str) -> SoResult<Mat<f64>> {
        let k = self.len();
        let n = codes.len();
        let total_len = g.checked_mul(k).ok_or_else(|| {
            SoError::NumericalInstability(format!("EstimateVec {label} buffer size overflow"))
        })?;
        let mut s_data = vec![0.0_f64; total_len];
        let mut exps = vec![0_i32; k];
        let mut active = vec![false; k];
        let mut any_scaled = false;
        let mut comp_opt: Option<Vec<so_linalg::NeumaierSum>> = None;

        let cols: Vec<&[f64]> = self
            .inner
            .estimates
            .iter()
            .map(|e| e.inner.contributions())
            .collect();

        // Fused 4-column tiled scatter reading `codes` once per 4 coordinates.
        let mut col_abs_sum = vec![0.0_f64; k];
        let mut col_max_abs = vec![0.0_f64; k];

        let mut j = 0usize;
        while j + 4 <= k {
            let (c0, c1, c2, c3) = (cols[j], cols[j + 1], cols[j + 2], cols[j + 3]);
            let (head, rest) = s_data[j * g..(j + 4) * g].split_at_mut(g);
            let (s1, rest) = rest.split_at_mut(g);
            let (s2, s3) = rest.split_at_mut(g);
            let s0 = head;
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            let (mut m0, mut m1, mut m2, mut m3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..n {
                let gi = codes[i];
                let (v0, v1, v2, v3) = (c0[i], c1[i], c2[i], c3[i]);
                let (av0, av1, av2, av3) = (v0.abs(), v1.abs(), v2.abs(), v3.abs());
                a0 += av0;
                a1 += av1;
                a2 += av2;
                a3 += av3;
                if av0 > m0 {
                    m0 = av0;
                }
                if av1 > m1 {
                    m1 = av1;
                }
                if av2 > m2 {
                    m2 = av2;
                }
                if av3 > m3 {
                    m3 = av3;
                }
                if gi < g {
                    s0[gi] += v0;
                    s1[gi] += v1;
                    s2[gi] += v2;
                    s3[gi] += v3;
                }
            }
            col_abs_sum[j] = a0;
            col_abs_sum[j + 1] = a1;
            col_abs_sum[j + 2] = a2;
            col_abs_sum[j + 3] = a3;
            col_max_abs[j] = m0;
            col_max_abs[j + 1] = m1;
            col_max_abs[j + 2] = m2;
            col_max_abs[j + 3] = m3;
            j += 4;
        }
        while j < k {
            let cj = cols[j];
            let sj = &mut s_data[j * g..(j + 1) * g];
            let mut a = 0.0_f64;
            let mut m = 0.0_f64;
            for (&v, &gi) in cj.iter().zip(codes.iter()) {
                let av = v.abs();
                a += av;
                if av > m {
                    m = av;
                }
                if gi < g {
                    sj[gi] += v;
                }
            }
            col_abs_sum[j] = a;
            col_max_abs[j] = m;
            j += 1;
        }

        // Validate conditioning per column; lazily replay extreme or cancelling columns.
        for col_idx in 0..k {
            let cmax = col_max_abs[col_idx];
            if cmax == 0.0 {
                continue;
            }
            let sj = &mut s_data[col_idx * g..(col_idx + 1) * g];
            let mut s_max = 0.0_f64;
            let mut all_finite = true;
            for &v in sj.iter() {
                if !v.is_finite() {
                    all_finite = false;
                    break;
                }
                let av = v.abs();
                if av > s_max {
                    s_max = av;
                }
            }
            let fast_ok = all_finite
                && cmax > 1e-120
                && cmax < 1e120
                && col_abs_sum[col_idx].is_finite()
                && s_max > 1e-120
                && s_max < 1e120
                && cmax <= 1e4 * s_max
                && col_abs_sum[col_idx] * 16.0 * f64::EPSILON <= 1e-11 * s_max;

            if fast_ok {
                active[col_idx] = true;
            } else {
                let comp = comp_opt.get_or_insert_with(|| vec![so_linalg::NeumaierSum::new(); g]);
                group_sum_slice_coded_into(cols[col_idx], codes, sj, comp)?;
                let mut exact_max = 0.0_f64;
                for &v in sj.iter() {
                    if !v.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "EstimateVec {label} cluster sum overflowed for coordinate {col_idx}"
                        )));
                    }
                    let av = v.abs();
                    if av > exact_max {
                        exact_max = av;
                    }
                }
                if exact_max == 0.0 {
                    sj.fill(0.0);
                } else {
                    active[col_idx] = true;
                    let ej = pow2_exponent(exact_pow2_scale(exact_max));
                    exps[col_idx] = ej;
                    if ej != 0 {
                        any_scaled = true;
                        for slot in sj.iter_mut() {
                            *slot = scale_by_pow2_exp(*slot, -ej);
                        }
                    }
                }
            }
        }

        let mut vcov = gram_xtx(mat_ref_col_major(&s_data, g, k)?)?;
        let sqrt_g = (g as f64).sqrt();
        let mut diag_tilde = vec![0.0_f64; k];
        for r in 0..k {
            if !active[r] {
                vcov[(r, r)] = 0.0;
                continue;
            }
            let mut tilde = vcov[(r, r)];
            if !tilde.is_finite() || tilde <= 0.0 {
                let col_r = &s_data[r * g..(r + 1) * g];
                tilde = compensated_dot(col_r, col_r)?;
            }
            diag_tilde[r] = tilde;
            let val = if any_scaled {
                scale_by_pow2_exp(tilde, exps[r].saturating_mul(2))
            } else {
                tilde
            };
            if !val.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec {label} covariance entry ({r}, {r}) overflowed"
                )));
            }
            if tilde > 0.0 && val == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec {label} variance entry ({r}, {r}) underflowed to zero"
                )));
            }
            vcov[(r, r)] = val;
        }
        for r in 0..k {
            if !active[r] {
                for l in (r + 1)..k {
                    vcov[(r, l)] = 0.0;
                    vcov[(l, r)] = 0.0;
                }
                continue;
            }
            for l in (r + 1)..k {
                if !active[l] {
                    vcov[(r, l)] = 0.0;
                    vcov[(l, r)] = 0.0;
                    continue;
                }
                let mut tilde = vcov[(r, l)];
                let bound = (diag_tilde[r] * diag_tilde[l]).sqrt();
                let err_est = sqrt_g * bound * 8.0 * f64::EPSILON;
                if !tilde.is_finite() || err_est > 1e-12 * tilde.abs().max(bound) {
                    let col_r = &s_data[r * g..(r + 1) * g];
                    let col_l = &s_data[l * g..(l + 1) * g];
                    tilde = compensated_dot(col_r, col_l)?;
                }
                let val = if any_scaled {
                    scale_by_pow2_exp(tilde, exps[r].saturating_add(exps[l]))
                } else {
                    tilde
                };
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec {label} covariance entry ({r}, {l}) overflowed"
                    )));
                }
                vcov[(r, l)] = val;
                vcov[(l, r)] = val;
            }
        }
        symmetrize(&mut vcov)?;
        Ok(vcov)
    }

    fn compute_cr0_vcov(&self, psd_policy: TwoWayPsdPolicy) -> SoResult<JointVcovReport> {
        let Some(clusters) = self.inner.sample.clusters() else {
            return Err(SoError::InvalidInput(
                "CR0 variance requires cluster labels on the root Sample".to_owned(),
            ));
        };
        let vcov = self.compute_one_way_gram(&clusters.codes, clusters.n_clusters, "CR0")?;

        Ok(JointVcovReport {
            vcov,
            vcov_kind: InferenceVcov::Cr0,
            psd_policy,
            was_non_psd: false,
            was_psd_clipped: false,
            min_raw_eigenvalue: None,
            resolved_hac_bandwidth: None,
            resolved_hac_max_lag: None,
            diagnostics: Vec::new(),
        })
    }

    fn compute_two_way_vcov(&self, psd_policy: TwoWayPsdPolicy) -> SoResult<JointVcovReport> {
        let Some(c1) = self.inner.sample.clusters() else {
            return Err(SoError::InvalidInput(
                "TwoWayCluster variance requires primary cluster labels on the root Sample"
                    .to_owned(),
            ));
        };
        let Some(c2) = self.inner.sample.second_clusters() else {
            return Err(SoError::InvalidInput(
                "TwoWayCluster variance requires second cluster labels on the root Sample"
                    .to_owned(),
            ));
        };
        let Some(c12) = self.inner.sample.cluster_intersections() else {
            return Err(SoError::InvalidInput(
                "TwoWayCluster variance requires cluster intersection codes on the root Sample"
                    .to_owned(),
            ));
        };

        let k = self.len();
        let g1 = c1.n_clusters;
        let g2 = c2.n_clusters;
        let g12 = c12.n_clusters;

        // Exact 0-ULP nested-cluster short-circuit:
        // g12 == g1 => c1 refines c2 => S1^T S1 - S12^T S12 === 0 identically => V = S2^T S2.
        // g12 == g2 => c2 refines c1 => S2^T S2 - S12^T S12 === 0 identically => V = S1^T S1.
        let v_raw = if g12 == g1 || g12 == g2 {
            let surviving = if g12 == g1 { c2 } else { c1 };
            self.compute_one_way_gram(&surviving.codes, surviving.n_clusters, "TwoWayCluster")?
        } else {
            let n = self.inner.sample.n_units();
            let s1_len = g1.checked_mul(k).ok_or_else(|| {
                SoError::NumericalInstability("TwoWayCluster S1 buffer size overflow".to_owned())
            })?;
            let s2_len = g2.checked_mul(k).ok_or_else(|| {
                SoError::NumericalInstability("TwoWayCluster S2 buffer size overflow".to_owned())
            })?;
            let s12_len = g12.checked_mul(k).ok_or_else(|| {
                SoError::NumericalInstability("TwoWayCluster S12 buffer size overflow".to_owned())
            })?;
            let mut s1_data = vec![0.0_f64; s1_len];
            let mut s2_data = vec![0.0_f64; s2_len];
            let mut s12_data = vec![0.0_f64; s12_len];

            let mut exps = vec![0_i32; k];
            let mut active = vec![false; k];
            let mut any_scaled = false;
            let mut col_abs_sum = vec![0.0_f64; k];
            let mut col_max_abs = vec![0.0_f64; k];

            let cols: Vec<&[f64]> = self
                .inner
                .estimates
                .iter()
                .map(|e| e.inner.contributions())
                .collect();
            let codes1 = &c1.codes;
            let codes2 = &c2.codes;
            let codes12 = &c12.codes;

            // Fused 4-column tiled single-pass scatter across all 3 cluster axes.
            let mut j = 0usize;
            while j + 4 <= k {
                let (c0, c1_v, c2_v, c3) = (cols[j], cols[j + 1], cols[j + 2], cols[j + 3]);

                let (a_s0, a_rest) = s1_data[j * g1..(j + 4) * g1].split_at_mut(g1);
                let (a_s1, a_rest) = a_rest.split_at_mut(g1);
                let (a_s2, a_s3) = a_rest.split_at_mut(g1);

                let (b_s0, b_rest) = s2_data[j * g2..(j + 4) * g2].split_at_mut(g2);
                let (b_s1, b_rest) = b_rest.split_at_mut(g2);
                let (b_s2, b_s3) = b_rest.split_at_mut(g2);

                let (ab_s0, ab_rest) = s12_data[j * g12..(j + 4) * g12].split_at_mut(g12);
                let (ab_s1, ab_rest) = ab_rest.split_at_mut(g12);
                let (ab_s2, ab_s3) = ab_rest.split_at_mut(g12);

                let (mut abs0, mut abs1, mut abs2, mut abs3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                let (mut max0, mut max1, mut max2, mut max3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

                for i in 0..n {
                    let i1 = codes1[i];
                    let i2 = codes2[i];
                    let i12 = codes12[i];
                    let (v0, v1, v2, v3) = (c0[i], c1_v[i], c2_v[i], c3[i]);
                    let (av0, av1, av2, av3) = (v0.abs(), v1.abs(), v2.abs(), v3.abs());
                    abs0 += av0;
                    abs1 += av1;
                    abs2 += av2;
                    abs3 += av3;
                    if av0 > max0 {
                        max0 = av0;
                    }
                    if av1 > max1 {
                        max1 = av1;
                    }
                    if av2 > max2 {
                        max2 = av2;
                    }
                    if av3 > max3 {
                        max3 = av3;
                    }
                    if i1 < g1 && i2 < g2 && i12 < g12 {
                        a_s0[i1] += v0;
                        a_s1[i1] += v1;
                        a_s2[i1] += v2;
                        a_s3[i1] += v3;

                        b_s0[i2] += v0;
                        b_s1[i2] += v1;
                        b_s2[i2] += v2;
                        b_s3[i2] += v3;

                        ab_s0[i12] += v0;
                        ab_s1[i12] += v1;
                        ab_s2[i12] += v2;
                        ab_s3[i12] += v3;
                    }
                }
                col_abs_sum[j] = abs0;
                col_abs_sum[j + 1] = abs1;
                col_abs_sum[j + 2] = abs2;
                col_abs_sum[j + 3] = abs3;
                col_max_abs[j] = max0;
                col_max_abs[j + 1] = max1;
                col_max_abs[j + 2] = max2;
                col_max_abs[j + 3] = max3;
                j += 4;
            }
            while j < k {
                let cj = cols[j];
                let a_sj = &mut s1_data[j * g1..(j + 1) * g1];
                let b_sj = &mut s2_data[j * g2..(j + 1) * g2];
                let ab_sj = &mut s12_data[j * g12..(j + 1) * g12];
                let mut abs_s = 0.0_f64;
                let mut max_s = 0.0_f64;
                for i in 0..n {
                    let i1 = codes1[i];
                    let i2 = codes2[i];
                    let i12 = codes12[i];
                    let v = cj[i];
                    let av = v.abs();
                    abs_s += av;
                    if av > max_s {
                        max_s = av;
                    }
                    if i1 < g1 && i2 < g2 && i12 < g12 {
                        a_sj[i1] += v;
                        b_sj[i2] += v;
                        ab_sj[i12] += v;
                    }
                }
                col_abs_sum[j] = abs_s;
                col_max_abs[j] = max_s;
                j += 1;
            }

            // Per-column conditioning check; lazily replay extreme or cancelling columns.
            let max_g = g1.max(g2).max(g12);
            let mut comp_opt: Option<Vec<so_linalg::NeumaierSum>> = None;

            for col_idx in 0..k {
                let cmax = col_max_abs[col_idx];
                if cmax == 0.0 {
                    continue;
                }
                let s1_col = &mut s1_data[col_idx * g1..(col_idx + 1) * g1];
                let s2_col = &mut s2_data[col_idx * g2..(col_idx + 1) * g2];
                let s12_col = &mut s12_data[col_idx * g12..(col_idx + 1) * g12];

                let mut s_max = 0.0_f64;
                let mut all_finite = true;
                for &v in s1_col.iter().chain(s2_col.iter()).chain(s12_col.iter()) {
                    if !v.is_finite() {
                        all_finite = false;
                        break;
                    }
                    let av = v.abs();
                    if av > s_max {
                        s_max = av;
                    }
                }

                let fast_ok = all_finite
                    && cmax > 1e-120
                    && cmax < 1e120
                    && col_abs_sum[col_idx].is_finite()
                    && s_max > 1e-120
                    && s_max < 1e120
                    && cmax <= 1e4 * s_max
                    && col_abs_sum[col_idx] * 16.0 * f64::EPSILON <= 1e-11 * s_max;

                if fast_ok {
                    active[col_idx] = true;
                } else {
                    let comp =
                        comp_opt.get_or_insert_with(|| vec![so_linalg::NeumaierSum::new(); max_g]);
                    group_sum_slice_coded_into(cols[col_idx], codes1, s1_col, &mut comp[..g1])?;
                    group_sum_slice_coded_into(cols[col_idx], codes2, s2_col, &mut comp[..g2])?;
                    group_sum_slice_coded_into(cols[col_idx], codes12, s12_col, &mut comp[..g12])?;

                    let mut exact_max = 0.0_f64;
                    for &v in s1_col.iter().chain(s2_col.iter()).chain(s12_col.iter()) {
                        if !v.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "EstimateVec TwoWayCluster cluster sum overflowed for coordinate {col_idx}"
                            )));
                        }
                        let av = v.abs();
                        if av > exact_max {
                            exact_max = av;
                        }
                    }
                    if exact_max == 0.0 {
                        s1_col.fill(0.0);
                        s2_col.fill(0.0);
                        s12_col.fill(0.0);
                    } else {
                        active[col_idx] = true;
                        let ej = pow2_exponent(exact_pow2_scale(exact_max));
                        exps[col_idx] = ej;
                        if ej != 0 {
                            any_scaled = true;
                            for slot in s1_col.iter_mut() {
                                *slot = scale_by_pow2_exp(*slot, -ej);
                            }
                            for slot in s2_col.iter_mut() {
                                *slot = scale_by_pow2_exp(*slot, -ej);
                            }
                            for slot in s12_col.iter_mut() {
                                *slot = scale_by_pow2_exp(*slot, -ej);
                            }
                        }
                    }
                }
            }

            // Three BLAS-3 SIMD Gram products: V_raw = S1^T S1 + S2^T S2 - S12^T S12.
            let v1 = gram_xtx(mat_ref_col_major(&s1_data, g1, k)?)?;
            let v2 = gram_xtx(mat_ref_col_major(&s2_data, g2, k)?)?;
            let v12 = gram_xtx(mat_ref_col_major(&s12_data, g12, k)?)?;

            let sqrt_g1 = (g1 as f64).sqrt();
            let sqrt_g2 = (g2 as f64).sqrt();
            let sqrt_g12 = (g12 as f64).sqrt();

            // Lazy exact `two_prod` + `neumaier_sum` replay buffer (allocated ONLY if an entry
            // exhibits CGM cancellation or non-positive diagonal).
            let mut terms: Vec<f64> = Vec::new();
            let exact_cgm_entry = |r: usize, l: usize, terms_buf: &mut Vec<f64>| -> SoResult<f64> {
                let terms_cap = 2usize.checked_mul(g1 + g2 + g12).ok_or_else(|| {
                    SoError::NumericalInstability("TwoWayCluster term count overflow".to_owned())
                })?;
                if terms_buf.capacity() < terms_cap {
                    terms_buf.reserve(terms_cap - terms_buf.len());
                }
                terms_buf.clear();
                let s1_r = &s1_data[r * g1..(r + 1) * g1];
                let s1_l = &s1_data[l * g1..(l + 1) * g1];
                for (&a, &b) in s1_r.iter().zip(s1_l.iter()) {
                    if a != 0.0 && b != 0.0 {
                        let (hi, lo) = two_prod(a, b);
                        terms_buf.push(hi);
                        terms_buf.push(lo);
                    }
                }
                let s2_r = &s2_data[r * g2..(r + 1) * g2];
                let s2_l = &s2_data[l * g2..(l + 1) * g2];
                for (&a, &b) in s2_r.iter().zip(s2_l.iter()) {
                    if a != 0.0 && b != 0.0 {
                        let (hi, lo) = two_prod(a, b);
                        terms_buf.push(hi);
                        terms_buf.push(lo);
                    }
                }
                let s12_r = &s12_data[r * g12..(r + 1) * g12];
                let s12_l = &s12_data[l * g12..(l + 1) * g12];
                for (&a, &b) in s12_r.iter().zip(s12_l.iter()) {
                    if a != 0.0 && b != 0.0 {
                        let (hi, lo) = two_prod(a, b);
                        terms_buf.push(-hi);
                        terms_buf.push(-lo);
                    }
                }
                neumaier_sum(terms_buf)
            };

            let mut v_raw = Mat::<f64>::zeros(k, k);
            let mut diag_abs_tilde = vec![0.0_f64; k];

            // Pass 1: diagonal entries (exact replay on non-positive or cancelling diagonals).
            for r in 0..k {
                if !active[r] {
                    continue;
                }
                let a_rr = v1[(r, r)];
                let b_rr = v2[(r, r)];
                let c_rr = v12[(r, r)];
                let mut tilde = (a_rr + b_rr) - c_rr;
                let err_est =
                    (sqrt_g1 * a_rr + sqrt_g2 * b_rr + sqrt_g12 * c_rr) * 8.0 * f64::EPSILON;
                if !tilde.is_finite()
                    || (tilde <= 0.0 && (a_rr + b_rr + c_rr) > 0.0)
                    || err_est > 1e-12 * tilde.abs()
                {
                    tilde = exact_cgm_entry(r, r, &mut terms)?;
                }
                diag_abs_tilde[r] = tilde.abs();
                let val = if any_scaled {
                    scale_by_pow2_exp(tilde, exps[r].saturating_mul(2))
                } else {
                    tilde
                };
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec TwoWayCluster covariance entry ({r}, {r}) overflowed"
                    )));
                }
                if tilde > 0.0 && val == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec TwoWayCluster variance entry ({r}, {r}) underflowed to zero"
                    )));
                }
                v_raw[(r, r)] = val;
            }

            // Pass 2: upper-triangle off-diagonals (exact replay only on cancelling entries).
            for r in 0..k {
                if !active[r] {
                    continue;
                }
                for l in (r + 1)..k {
                    if !active[l] {
                        continue;
                    }
                    let mut tilde = (v1[(r, l)] + v2[(r, l)]) - v12[(r, l)];
                    let a_b = (v1[(r, r)] * v1[(l, l)]).sqrt();
                    let b_b = (v2[(r, r)] * v2[(l, l)]).sqrt();
                    let c_b = (v12[(r, r)] * v12[(l, l)]).sqrt();
                    let err_est =
                        (sqrt_g1 * a_b + sqrt_g2 * b_b + sqrt_g12 * c_b) * 8.0 * f64::EPSILON;
                    let scale_ref = tilde
                        .abs()
                        .max((diag_abs_tilde[r] * diag_abs_tilde[l]).sqrt());
                    if !tilde.is_finite() || err_est > 1e-12 * scale_ref {
                        tilde = exact_cgm_entry(r, l, &mut terms)?;
                    }
                    let val = if any_scaled {
                        scale_by_pow2_exp(tilde, exps[r].saturating_add(exps[l]))
                    } else {
                        tilde
                    };
                    if !val.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "EstimateVec TwoWayCluster covariance entry ({r}, {l}) overflowed"
                        )));
                    }
                    v_raw[(r, l)] = val;
                    v_raw[(l, r)] = val;
                }
            }
            symmetrize(&mut v_raw)?;
            v_raw
        };

        let eig = SymEigSolver::factor_with_par(v_raw.as_ref(), Par::Seq)?;
        let eigs = eig.eigenvalues();
        let lambda_min = eigs.first().copied().unwrap_or(0.0);
        let lambda_max_pos = eigs.last().copied().unwrap_or(0.0).max(0.0);
        let tau_psd = (k as f64) * 16.0 * f64::EPSILON * lambda_max_pos;
        let was_non_psd = lambda_min < -tau_psd;

        let mut diagnostics = Vec::new();
        let (vcov, was_psd_clipped) = match psd_policy {
            TwoWayPsdPolicy::RawUnclipped => {
                if was_non_psd {
                    diagnostics.push(format!(
                        "TwoWayCluster raw CGM covariance is non-PSD (lambda_min={lambda_min:.6e} < -tau_psd={:.6e}); returning unclipped matrix under TwoWayPsdPolicy::RawUnclipped",
                        -tau_psd
                    ));
                }
                (v_raw, false)
            }
            TwoWayPsdPolicy::StrictReject => {
                if was_non_psd {
                    return Err(SoError::NumericalInstability(format!(
                        "TwoWayCluster raw CGM covariance is non-PSD (lambda_min={lambda_min:.6e} < -{tau_psd:.6e}) under TwoWayPsdPolicy::StrictReject"
                    )));
                }
                let mat = if lambda_min < 0.0 {
                    let mut proj = eig.nearest_psd(0.0)?;
                    symmetrize(&mut proj)?;
                    proj
                } else {
                    v_raw
                };
                (mat, false)
            }
            TwoWayPsdPolicy::ClipZero => {
                if lambda_min < 0.0 {
                    let mut proj = eig.nearest_psd(0.0)?;
                    symmetrize(&mut proj)?;
                    if was_non_psd {
                        diagnostics.push(format!(
                            "TwoWayCluster raw CGM covariance had negative eigenvalue lambda_min={lambda_min:.6e}; spectrally floored to PSD under TwoWayPsdPolicy::ClipZero"
                        ));
                    }
                    (proj, was_non_psd)
                } else {
                    (v_raw, false)
                }
            }
        };

        Ok(JointVcovReport {
            vcov,
            vcov_kind: InferenceVcov::TwoWayCluster,
            psd_policy,
            was_non_psd,
            was_psd_clipped,
            min_raw_eigenvalue: Some(lambda_min),
            resolved_hac_bandwidth: None,
            resolved_hac_max_lag: None,
            diagnostics,
        })
    }

    fn compute_hac_vcov(
        &self,
        spec: HacSpec,
        driscoll_kraay: bool,
        psd_policy: TwoWayPsdPolicy,
    ) -> SoResult<JointVcovReport> {
        let t_periods = validate_hac_design_sample(&self.inner.sample, spec, driscoll_kraay)?;
        let Some(ta) = self.inner.sample.time_axis_index() else {
            return Err(SoError::InvalidInput(
                "HAC requires a root Sample with an attached TimeAxis".to_owned(),
            ));
        };

        let k = self.len();
        let mut exps = vec![0_i32; k];
        let mut active = vec![false; k];
        let mut u_scaled: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut period_buf = vec![0.0_f64; t_periods];
        let mut comp = vec![so_linalg::NeumaierSum::new(); t_periods];

        for j in 0..k {
            let c = self.inner.estimates[j].inner.contributions();
            if driscoll_kraay && ta.has_duplicates {
                let Some(codes) = ta.period_codes.as_deref() else {
                    return Err(SoError::InvalidInput(
                        "DriscollKraay requires period codes for duplicate timestamps".to_owned(),
                    ));
                };
                group_sum_slice_coded_into(c, codes, &mut period_buf, &mut comp)?;
            } else if let Some(order) = ta.sorted_root_order.as_deref() {
                for (t, &root_idx) in order.iter().enumerate() {
                    period_buf[t] = c[root_idx];
                }
            } else {
                period_buf.copy_from_slice(c);
            }

            let mut max_abs = 0.0_f64;
            for &v in &period_buf {
                if !v.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec HAC series contains non-finite value at coordinate {j}"
                    )));
                }
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            if max_abs == 0.0 {
                u_scaled.push(Vec::new());
            } else {
                active[j] = true;
                let ej = pow2_exponent(exact_pow2_scale(max_abs));
                exps[j] = ej;
                u_scaled.push(
                    period_buf
                        .iter()
                        .map(|&v| scale_by_pow2_exp(v, -ej))
                        .collect(),
                );
            }
        }

        let any_active = active.iter().any(|&a| a);
        let vcov_kind = if driscoll_kraay {
            InferenceVcov::DriscollKraay(spec)
        } else {
            InferenceVcov::Hac(spec)
        };
        if !any_active {
            return Ok(JointVcovReport {
                vcov: Mat::<f64>::zeros(k, k),
                vcov_kind,
                psd_policy,
                was_non_psd: false,
                was_psd_clipped: false,
                min_raw_eigenvalue: None,
                resolved_hac_bandwidth: Some(0.0),
                resolved_hac_max_lag: Some(0),
                diagnostics: Vec::new(),
            });
        }

        let (bw, max_lag) = if let Some(pair) = fixed_hac_bandwidth_and_lag(t_periods, spec) {
            pair
        } else {
            // Standardize active columns to unit L2 energy so multivariate auto-bandwidth
            // is strictly scale- and sign-invariant and matches 1D auto-bandwidth at k == 1.
            let mut unit_cols: Vec<Vec<f64>> = Vec::new();
            for j in 0..k {
                if !active[j] {
                    continue;
                }
                let norm = l2_norm(&u_scaled[j]);
                if !norm.is_finite() || norm <= 0.0 {
                    continue;
                }
                unit_cols.push(u_scaled[j].iter().map(|&v| v / norm).collect());
            }
            resolve_multivariate_hac_bandwidth(&unit_cols, t_periods, spec)?
        };

        let mut vcov = Mat::<f64>::zeros(k, k);
        for j in 0..k {
            if !active[j] {
                continue;
            }
            for l in j..k {
                if !active[l] {
                    continue;
                }
                let mut acc = NeumaierSum::new();
                acc.add(compensated_dot(&u_scaled[j], &u_scaled[l])?);
                if max_lag > 0 && bw > 0.0 {
                    for lag in 1..=max_lag {
                        let w = hac_kernel_weight(spec.kernel, (lag as f64) / bw);
                        if w == 0.0 {
                            continue;
                        }
                        if j == l {
                            let gl = compensated_dot(
                                &u_scaled[j][lag..],
                                &u_scaled[j][..t_periods - lag],
                            )?;
                            acc.add(2.0 * w * gl);
                        } else {
                            let g_jl = compensated_dot(
                                &u_scaled[j][lag..],
                                &u_scaled[l][..t_periods - lag],
                            )?;
                            let g_lj = compensated_dot(
                                &u_scaled[l][lag..],
                                &u_scaled[j][..t_periods - lag],
                            )?;
                            acc.add(w * (g_jl + g_lj));
                        }
                    }
                }
                let tilde = acc.sum();
                if j == l && (!tilde.is_finite() || tilde <= 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec HAC diagonal variance ({j}, {j}) evaluated to non-positive value {tilde:.6e}"
                    )));
                }
                let val = scale_by_pow2_exp(tilde, exps[j].saturating_add(exps[l]));
                if !val.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec HAC covariance entry ({j}, {l}) overflowed"
                    )));
                }
                if j == l && val == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec HAC variance entry ({j}, {j}) underflowed to zero"
                    )));
                }
                vcov[(j, l)] = val;
                vcov[(l, j)] = val;
            }
        }
        symmetrize(&mut vcov)?;

        Ok(JointVcovReport {
            vcov,
            vcov_kind,
            psd_policy,
            was_non_psd: false,
            was_psd_clipped: false,
            min_raw_eigenvalue: None,
            resolved_hac_bandwidth: Some(bw),
            resolved_hac_max_lag: Some(max_lag),
            diagnostics: Vec::new(),
        })
    }

    /// Evaluate the joint asymptotic $\chi^2_k$ Wald test of $H_0: \theta = \theta_0$
    /// (using `null` when `Some`, otherwise `vec![req.null; k]`).
    ///
    /// Fails explicitly with [`SoError::SingularMatrix`] on degenerate zero-variance
    /// coordinates or rank-deficient PSD covariances, and with
    /// [`SoError::NumericalInstability`] on negative variances or indefinite raw two-way CGM
    /// covariance under [`TwoWayPsdPolicy::RawUnclipped`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `null` has length `!= self.len()`,
    /// [`SoError::NonFiniteInput`] or [`SoError::InvalidInput`] on invalid request inputs,
    /// [`SoError::InsufficientObservations`] on design violations, [`SoError::SingularMatrix`]
    /// on singular or degenerate covariance, or [`SoError::NumericalInstability`] on
    /// indefinite covariance or precision/overflow failures.
    pub fn joint_wald(
        &self,
        req: &InferenceRequest,
        null: Option<&[f64]>,
    ) -> SoResult<JointWaldResult> {
        let z_crit = validate_request(req)?;
        let k = self.len();
        let null_vec = match null {
            Some(s) => {
                if s.len() != k {
                    return Err(SoError::DimensionMismatch {
                        context: "EstimateVec::joint_wald null".to_owned(),
                        expected: k,
                        actual: s.len(),
                    });
                }
                validate_finite_slice("null", s)?;
                s.to_vec()
            }
            None => vec![req.null; k],
        };

        let _ = validate_design_leaves(
            &self.inner.sample,
            &self.inner.leaves,
            &self.inner.union_support,
            req.vcov,
        )?;

        let mut scratch = ClusterScratch::default();
        let denominator_checks = evaluate_denominators_slice(
            &self.inner.denominators,
            req.vcov,
            req.psd_policy,
            z_crit,
            &mut scratch,
        )?;

        let unstable_labels: Vec<&str> = denominator_checks
            .iter()
            .filter(|chk| !chk.stable)
            .map(|chk| chk.label.as_str())
            .collect();
        if !unstable_labels.is_empty() {
            let diagnostics = vec![format!(
                "unstable random denominator(s) with |d| <= z * SE(d) under {} at alpha={}: {}",
                req.vcov.as_str(),
                req.alpha,
                unstable_labels.join(", ")
            )];
            return Ok(JointWaldResult {
                statistic: None,
                df: k,
                p_value: None,
                log_p_value: None,
                p_value_underflow: false,
                estimates: self.inner.values.clone(),
                null: null_vec,
                std_errors: None,
                vcov_mat: None,
                status: InferenceStatus::UnstableDenominator,
                alpha: req.alpha,
                vcov: req.vcov,
                denominator_checks,
                diagnostics,
            });
        }

        let rep = self.vcov_with_policy(req.vcov, req.psd_policy)?;
        let mut diagnostics = rep.diagnostics;
        let mut std_errors = Vec::with_capacity(k);
        let mut t_vec = Vec::with_capacity(k);

        for j in 0..k {
            let vjj = rep.vcov[(j, j)];
            if !vjj.is_finite() || vjj < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::joint_wald: non-finite or negative diagonal variance ({vjj:.6e}) at coordinate {j}"
                )));
            }
            if vjj == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "EstimateVec::joint_wald: zero variance at coordinate {j} (`{}`)",
                    self.inner.names[j]
                )));
            }
            let se_j = vjj.sqrt();
            if !se_j.is_finite() || se_j <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::joint_wald: invalid standard error at coordinate {j}"
                )));
            }
            std_errors.push(se_j);

            let est_inner = &self.inner.estimates[j].inner;
            let ((d_hi, d_lo), sub_err) =
                dd_add_with_err(est_inner.value(), est_inner.value_lo(), -null_vec[j], 0.0)?;
            let total_err = est_inner.value_err_bound() + sub_err;
            if !total_err.is_finite() || total_err > 1e-3 * se_j {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::joint_wald: scalar precision bound ({total_err:.3e}) exceeds 1e-3 * SE ({se_j:.3e}) at coordinate {j}"
                )));
            }
            let tj = d_hi / se_j + d_lo / se_j;
            if !tj.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::joint_wald: studentized deviation overflowed at coordinate {j}"
                )));
            }
            t_vec.push(tj);
        }

        let corr = build_studentized_corr(rep.vcov.as_ref(), &std_errors, rep.was_non_psd)?;

        // Dual Cholesky + thin-SVD rank/condition gate.
        let chol = match CholeskySolver::factor_with_par(corr.as_ref(), Par::Seq) {
            Ok(c) => c,
            Err(err) => {
                if rep.was_non_psd {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec::joint_wald: raw unclipped two-way CGM covariance is indefinite: {err}"
                    )));
                }
                return Err(SoError::SingularMatrix(format!(
                    "EstimateVec::joint_wald: joint covariance matrix is singular or rank-deficient: {err}"
                )));
            }
        };
        let svd = SvdSolver::factor_thin_with_par(corr.as_ref(), Par::Seq)?;
        let svals = svd.singular_values();
        let s_max = svals.first().copied().unwrap_or(0.0);
        let s_min = svals.last().copied().unwrap_or(0.0);
        if !s_max.is_finite()
            || !s_min.is_finite()
            || s_max <= 0.0
            || s_min <= (k as f64) * 1e-12 * s_max
        {
            return Err(SoError::SingularMatrix(format!(
                "EstimateVec::joint_wald: correlation matrix is numerically rank-deficient (s_min={s_min:.3e}, s_max={s_max:.3e})"
            )));
        }

        let z_col = chol.solve_lower(col_ref_from_slice(&t_vec))?;
        let z_vec = col_to_vec(z_col.as_ref());
        let z_norm = l2_norm(&z_vec);
        let w = z_norm * z_norm;
        if !w.is_finite() {
            return Err(SoError::NumericalInstability(
                "EstimateVec::joint_wald: Wald statistic overflowed to non-finite value".to_owned(),
            ));
        }

        let raw_p = if w == 0.0 {
            1.0
        } else {
            gammaincc(0.5 * (k as f64), 0.5 * w)
        };
        let log_p = chi2_log_sf(k, w, z_norm, raw_p);
        let p_value_underflow = w > 0.0 && raw_p == 0.0;
        let p_value = if p_value_underflow {
            diagnostics.push(format!(
                "joint Wald chi2({k}) p-value underflowed to 0.0 in f64 for W={w:.6}; inspect log_p_value"
            ));
            None
        } else {
            Some(raw_p.clamp(0.0, 1.0))
        };
        let log_p_value = log_p.is_finite().then_some(log_p);

        Ok(JointWaldResult {
            statistic: Some(w),
            df: k,
            p_value,
            log_p_value,
            p_value_underflow,
            estimates: self.inner.values.clone(),
            null: null_vec,
            std_errors: Some(std_errors),
            vcov_mat: Some(rep.vcov),
            status: InferenceStatus::Ok,
            alpha: req.alpha,
            vcov: req.vcov,
            denominator_checks,
            diagnostics,
        })
    }

    /// Form a single linear contrast $\sum_{j=0}^{k-1} w_j \hat{\theta}_j$ as a composable
    /// [`Estimate`], preserving two-part scalar center accuracy and merging provenance
    /// strictly across active indices $\{j : w_j \ne 0\}$ (or full union when $w = \mathbf{0}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `weights.len() != self.len()`,
    /// [`SoError::NonFiniteInput`] if any weight is non-finite, or
    /// [`SoError::NumericalInstability`] on overflow or single-term nonzero underflow.
    pub fn linear_contrast(&self, weights: &[f64], label: Option<&str>) -> SoResult<Estimate> {
        let k = self.len();
        if weights.len() != k {
            return Err(SoError::DimensionMismatch {
                context: "EstimateVec::linear_contrast weights".to_owned(),
                expected: k,
                actual: weights.len(),
            });
        }
        validate_finite_slice("weights", weights)?;

        let active_indices: Vec<usize> = weights
            .iter()
            .enumerate()
            .filter_map(|(j, &w)| (w != 0.0).then_some(j))
            .collect();

        let n_root = self.inner.sample.n_units();
        let out_label = label
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("linear_contrast({k})"));

        if active_indices.is_empty() {
            return Ok(EstimateInner::from_composed_parts(
                Arc::clone(&self.inner.sample),
                0.0,
                0.0,
                0.0,
                vec![0.0_f64; n_root],
                self.inner.union_support.clone(),
                Arc::clone(&self.inner.leaves),
                Arc::clone(&self.inner.denominators),
                out_label,
            ));
        }

        // Two-part scalar center via `two_prod` + `dd_add_with_err` (zero `.mul_add()`).
        let mut acc_hi = 0.0_f64;
        let mut acc_lo = 0.0_f64;
        let mut err_bound = 0.0_f64;
        for &j in &active_indices {
            let wj = weights[j];
            let ei = &self.inner.estimates[j].inner;
            let vh = ei.value();
            let vl = ei.value_lo();
            if vh != 0.0 || vl != 0.0 {
                let (p_hi, p_lo1) = two_prod(wj, vh);
                if !p_hi.is_finite() || !p_lo1.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec::linear_contrast: non-finite scalar product at index {j}"
                    )));
                }
                let ((t_hi, t_lo), e_t) = if vl != 0.0 {
                    let p_lo2 = wj * vl;
                    if !p_lo2.is_finite() {
                        return Err(SoError::NumericalInstability(format!(
                            "EstimateVec::linear_contrast: non-finite low scalar product at index {j}"
                        )));
                    }
                    dd_add_with_err(p_hi, p_lo1, p_lo2, 0.0)?
                } else {
                    ((p_hi, p_lo1), 0.0)
                };
                let ((n_hi, n_lo), e_a) = dd_add_with_err(acc_hi, acc_lo, t_hi, t_lo)?;
                acc_hi = n_hi;
                acc_lo = n_lo;
                err_bound += e_t + e_a;
            }
            if ei.value_err_bound() > 0.0 {
                err_bound += wj.abs() * ei.value_err_bound();
            }
        }
        if !acc_hi.is_finite() || !acc_lo.is_finite() || !err_bound.is_finite() {
            return Err(SoError::NumericalInstability(
                "EstimateVec::linear_contrast: scalar center or error bound overflowed".to_owned(),
            ));
        }

        // Merge support, leaves, and denominators strictly across active indices.
        let first_j = active_indices[0];
        let mut support = self.inner.estimates[first_j].inner.support().clone();
        let mut leaves: Arc<[LeafRecord]> =
            Arc::from(self.inner.estimates[first_j].inner.leaves().to_vec());
        let mut denominators: Arc<[Arc<EstimateInner>]> =
            Arc::from(self.inner.estimates[first_j].inner.denominators().to_vec());
        for &j in &active_indices[1..] {
            let ei = &self.inner.estimates[j].inner;
            support = support.union(ei.support());
            leaves = merge_leaves(&leaves, ei.leaves());
            denominators = merge_denominators(&denominators, ei.denominators(), None);
        }

        // Root-aligned signed contributions.
        let mut contribs = vec![0.0_f64; n_root];
        if active_indices.len() == 1 {
            let j0 = active_indices[0];
            let w0 = weights[j0];
            for (i, (&ci, slot)) in self.inner.estimates[j0]
                .inner
                .contributions()
                .iter()
                .zip(contribs.iter_mut())
                .enumerate()
            {
                if ci == 0.0 {
                    continue;
                }
                let prod = w0 * ci;
                if !prod.is_finite() || prod == 0.0 {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec::linear_contrast: nonzero scaled contribution not representable at root index {i}"
                    )));
                }
                *slot = prod;
            }
        } else {
            let active_refs: Vec<(f64, &[f64])> = active_indices
                .iter()
                .map(|&j| (weights[j], self.inner.estimates[j].inner.contributions()))
                .collect();
            for (i, slot) in contribs.iter_mut().enumerate() {
                let mut acc = NeumaierSum::new();
                for &(wj, slice) in &active_refs {
                    let ci = slice[i];
                    if ci == 0.0 {
                        continue;
                    }
                    let prod = wj * ci;
                    if !prod.is_finite() || prod == 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "EstimateVec::linear_contrast: nonzero scaled contribution not representable at root index {i}"
                        )));
                    }
                    acc.add(prod);
                }
                let sum = acc.sum();
                if !sum.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "EstimateVec::linear_contrast: non-finite contribution sum at root index {i}"
                    )));
                }
                *slot = sum;
            }
        }

        Ok(EstimateInner::from_composed_parts(
            Arc::clone(&self.inner.sample),
            acc_hi,
            acc_lo,
            err_bound,
            contribs,
            support,
            leaves,
            denominators,
            out_label,
        ))
    }

    /// Apply a $q \times k$ contrast matrix $L$ row-by-row to produce a $q$-element [`EstimateVec`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `contrast_mat.nrows() == 0`,
    /// [`SoError::DimensionMismatch`] if `contrast_mat.ncols() != self.len()` or `labels`
    /// length differs from `q`, [`SoError::NonFiniteInput`] if `contrast_mat` contains
    /// non-finite values, or propagates errors from [`EstimateVec::linear_contrast`].
    pub fn linear_contrasts(
        &self,
        contrast_mat: MatRef<'_, f64>,
        labels: Option<&[String]>,
    ) -> SoResult<Self> {
        let q = contrast_mat.nrows();
        let k = self.len();
        if q == 0 {
            return Err(SoError::InvalidInput(
                "EstimateVec::linear_contrasts requires at least 1 contrast row".to_owned(),
            ));
        }
        if contrast_mat.ncols() != k {
            return Err(SoError::DimensionMismatch {
                context: "EstimateVec::linear_contrasts cols".to_owned(),
                expected: k,
                actual: contrast_mat.ncols(),
            });
        }
        if let Some(lbls) = labels
            && lbls.len() != q
        {
            return Err(SoError::DimensionMismatch {
                context: "EstimateVec::linear_contrasts labels".to_owned(),
                expected: q,
                actual: lbls.len(),
            });
        }
        validate_finite_mat("contrast_mat", contrast_mat)?;

        let mut row_buf = vec![0.0_f64; k];
        let mut out_ests = Vec::with_capacity(q);
        for r in 0..q {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = contrast_mat[(r, j)];
            }
            let lbl = labels.map(|ls| ls[r].as_str());
            let default_lbl = format!("contrast[{r}]");
            out_ests.push(self.linear_contrast(&row_buf, Some(lbl.unwrap_or(&default_lbl)))?);
        }
        let vec = Self::new(out_ests)?;
        if let Some(lbls) = labels {
            vec.with_names(lbls.to_vec())
        } else {
            Ok(vec)
        }
    }

    /// Evaluate deterministic multiplier simultaneous sup-$t$ confidence bands using `req`,
    /// `n_draws` ($\ge 100$), and deterministic `seed`.
    ///
    /// # Errors
    ///
    /// Propagates all validation, design, denominator, covariance, and numerical errors from
    /// [`EstimateVec::simultaneous_ci_with_config`].
    pub fn simultaneous_ci(
        &self,
        req: &InferenceRequest,
        n_draws: usize,
        seed: u64,
    ) -> SoResult<SimultaneousCiResult> {
        let cfg = SimultaneousCiConfig {
            vcov: req.vcov,
            psd_policy: req.psd_policy,
            alpha: req.alpha,
            null: req.null,
            n_draws,
            seed,
        };
        self.simultaneous_ci_with_config(&cfg)
    }

    /// Evaluate deterministic multiplier simultaneous sup-$t$ confidence bands and single-step
    /// max-$|t|$ FWER-adjusted p-values under `config`.
    ///
    /// Supports both full-rank SPD ($k \le p$) and rank-deficient PSD ($k > p$, e.g.
    /// multi-point prediction curves or all-pairwise contrasts) correlation structures via
    /// canonicalized spectral factorization.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] / [`SoError::NonFiniteInput`] on invalid `config`,
    /// [`SoError::InsufficientObservations`] on design violations, [`SoError::SingularMatrix`]
    /// if any coordinate has exact zero variance, or [`SoError::NumericalInstability`] on
    /// negative variance, genuinely indefinite covariance, or precision/overflow failures.
    pub fn simultaneous_ci_with_config(
        &self,
        config: &SimultaneousCiConfig,
    ) -> SoResult<SimultaneousCiResult> {
        config.validate()?;
        let k = self.len();
        let pointwise_crit_value = validate_alpha_z_crit(config.alpha)?;
        let bonferroni_crit_value = validate_alpha_z_crit(config.alpha / (k as f64))?;

        let _ = validate_design_leaves(
            &self.inner.sample,
            &self.inner.leaves,
            &self.inner.union_support,
            config.vcov,
        )?;

        let mut scratch = ClusterScratch::default();
        let denominator_checks = evaluate_denominators_slice(
            &self.inner.denominators,
            config.vcov,
            config.psd_policy,
            pointwise_crit_value,
            &mut scratch,
        )?;

        let unstable_labels: Vec<&str> = denominator_checks
            .iter()
            .filter(|chk| !chk.stable)
            .map(|chk| chk.label.as_str())
            .collect();
        if !unstable_labels.is_empty() {
            let diagnostics = vec![format!(
                "unstable random denominator(s) with |d| <= z * SE(d) under {} at alpha={}: {}",
                config.vcov.as_str(),
                config.alpha,
                unstable_labels.join(", ")
            )];
            return Ok(SimultaneousCiResult {
                names: self.inner.names.clone(),
                estimates: self.inner.values.clone(),
                std_errors: None,
                conf_ints: None,
                half_widths: None,
                adj_p_values: None,
                crit_value: None,
                pointwise_crit_value,
                bonferroni_crit_value,
                correlation_rank: None,
                status: InferenceStatus::UnstableDenominator,
                alpha: config.alpha,
                vcov: config.vcov,
                n_draws: config.n_draws,
                seed: config.seed,
                denominator_checks,
                diagnostics,
            });
        }

        let rep = self.vcov_with_policy(config.vcov, config.psd_policy)?;
        let mut diagnostics = rep.diagnostics;
        let mut std_errors = Vec::with_capacity(k);
        let mut abs_obs_t = Vec::with_capacity(k);

        for j in 0..k {
            let vjj = rep.vcov[(j, j)];
            if !vjj.is_finite() || vjj < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: non-finite or negative variance ({vjj:.6e}) at coordinate {j}"
                )));
            }
            if vjj == 0.0 {
                return Err(SoError::SingularMatrix(format!(
                    "EstimateVec::simultaneous_ci: zero variance at coordinate {j} (`{}`)",
                    self.inner.names[j]
                )));
            }
            let se_j = vjj.sqrt();
            if !se_j.is_finite() || se_j <= 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: invalid standard error at coordinate {j}"
                )));
            }
            let est_inner = &self.inner.estimates[j].inner;
            let ((d_hi, d_lo), sub_err) =
                dd_add_with_err(est_inner.value(), est_inner.value_lo(), -config.null, 0.0)?;
            let total_err = est_inner.value_err_bound() + sub_err;
            if !total_err.is_finite() || total_err > 1e-3 * se_j {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: scalar precision bound ({total_err:.3e}) exceeds 1e-3 * SE ({se_j:.3e}) at coordinate {j}"
                )));
            }
            let tj = (d_hi / se_j + d_lo / se_j).abs();
            if !tj.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: studentized statistic overflowed at coordinate {j}"
                )));
            }
            std_errors.push(se_j);
            abs_obs_t.push(tj);
        }

        let corr = build_studentized_corr(rep.vcov.as_ref(), &std_errors, rep.was_non_psd)?;

        enum CorrFactor {
            PackedLowerTri(Vec<f64>),
            RowMajorEigen { data: Vec<f64>, rank: usize },
        }

        let (factor, corr_rank) =
            if let Ok(chol) = CholeskySolver::factor_with_par(corr.as_ref(), Par::Seq) {
                let l_mat = chol.lower_factor();
                let mut min_diag = f64::INFINITY;
                for j in 0..k {
                    let d = l_mat[(j, j)];
                    if d < min_diag {
                        min_diag = d;
                    }
                }
                if min_diag.is_finite() && min_diag > 1e-5 {
                    let mut packed = Vec::with_capacity(k * (k + 1) / 2);
                    for j in 0..k {
                        for c in 0..=j {
                            packed.push(l_mat[(j, c)]);
                        }
                    }
                    (CorrFactor::PackedLowerTri(packed), k)
                } else {
                    let (data, r) = factor_psd_correlation_canonical(corr.as_ref())?;
                    (CorrFactor::RowMajorEigen { data, rank: r }, r)
                }
            } else {
                let (data, r) = factor_psd_correlation_canonical(corr.as_ref())?;
                (CorrFactor::RowMajorEigen { data, rank: r }, r)
            };

        let mut rng = SoRng::replicate_stream(config.seed, TAG_SUP_T, 0);
        let b_draws = config.n_draws;
        let mut max_stats = vec![0.0_f64; b_draws];
        let mut xi_stack = [0.0_f64; 64];
        let mut xi_heap = if corr_rank > 64 {
            vec![0.0_f64; corr_rank]
        } else {
            Vec::new()
        };
        let xi: &mut [f64] = if corr_rank <= 64 {
            &mut xi_stack[..corr_rank]
        } else {
            &mut xi_heap[..corr_rank]
        };

        match &factor {
            CorrFactor::PackedLowerTri(packed) => {
                for slot in &mut max_stats {
                    for z in xi.iter_mut() {
                        *z = rng.standard_normal();
                    }
                    let mut m_val = 0.0_f64;
                    let mut offset = 0usize;
                    for j in 0..k {
                        let len = j + 1;
                        let row = &packed[offset..offset + len];
                        offset += len;
                        let zj = dot4_plain(row, &xi[..len]).abs();
                        if zj > m_val {
                            m_val = zj;
                        }
                    }
                    *slot = m_val;
                }
            }
            CorrFactor::RowMajorEigen { data, rank } => {
                let r = *rank;
                for slot in &mut max_stats {
                    for z in xi.iter_mut() {
                        *z = rng.standard_normal();
                    }
                    let mut m_val = 0.0_f64;
                    for j in 0..k {
                        let row = &data[j * r..(j + 1) * r];
                        let zj = dot4_plain(row, xi).abs();
                        if zj > m_val {
                            m_val = zj;
                        }
                    }
                    *slot = m_val;
                }
            }
        }

        // Single-step max-|t| FWER-adjusted p-values BEFORE partitioning `max_stats`.
        let mut exceed_counts = vec![0usize; k];
        for &t_star in &max_stats {
            for (cnt, &obs_t) in exceed_counts.iter_mut().zip(abs_obs_t.iter()) {
                if t_star >= obs_t {
                    *cnt += 1;
                }
            }
        }
        let denom_b = (b_draws + 1) as f64;
        let adj_p_values: Vec<f64> = exceed_counts
            .into_iter()
            .map(|c| ((1 + c) as f64) / denom_b)
            .collect();

        // Exact O(B) R7 quantile at p = 1 - alpha (0-ULP identical to `quantile_r7_sorted`).
        let crit_value = quantile_r7_select_in_place(&mut max_stats, 1.0 - config.alpha);
        if !crit_value.is_finite() || crit_value <= 0.0 {
            return Err(SoError::NumericalInstability(format!(
                "EstimateVec::simultaneous_ci: invalid simulated critical value {crit_value}"
            )));
        }

        let raw_level = 1.0 - config.alpha;
        let ci_level = if raw_level < 1.0 {
            raw_level
        } else {
            diagnostics.push(format!(
                "confidence level 1 - alpha saturated to 1.0 in f64 for alpha={:e}; ConfInt.level stores nearest representable value < 1.0",
                config.alpha
            ));
            1.0_f64.next_down()
        };

        let mut half_widths = Vec::with_capacity(k);
        let mut conf_ints = Vec::with_capacity(k);
        for j in 0..k {
            let hw = crit_value * std_errors[j];
            if !hw.is_finite() || hw == 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: half-width overflowed or underflowed at coordinate {j}"
                )));
            }
            let est_inner = &self.inner.estimates[j].inner;
            let (lower, upper) = if est_inner.value_lo() == 0.0 {
                (est_inner.value() - hw, est_inner.value() + hw)
            } else {
                let ((lo_hi, _), _) =
                    dd_add_with_err(est_inner.value(), est_inner.value_lo(), -hw, 0.0)?;
                let ((hi_hi, _), _) =
                    dd_add_with_err(est_inner.value(), est_inner.value_lo(), hw, 0.0)?;
                (lo_hi, hi_hi)
            };
            if !lower.is_finite() || !upper.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "EstimateVec::simultaneous_ci: interval endpoint overflowed at coordinate {j}"
                )));
            }
            half_widths.push(hw);
            conf_ints.push(ConfInt::new(lower, upper, ci_level)?);
        }

        Ok(SimultaneousCiResult {
            names: self.inner.names.clone(),
            estimates: self.inner.values.clone(),
            std_errors: Some(std_errors),
            conf_ints: Some(conf_ints),
            half_widths: Some(half_widths),
            adj_p_values: Some(adj_p_values),
            crit_value: Some(crit_value),
            pointwise_crit_value,
            bonferroni_crit_value,
            correlation_rank: Some(corr_rank),
            status: InferenceStatus::Ok,
            alpha: config.alpha,
            vcov: config.vcov,
            n_draws: config.n_draws,
            seed: config.seed,
            denominator_checks,
            diagnostics,
        })
    }

    /// Evaluate pointwise [`Inference`] for every coordinate in `self` under `req`.
    ///
    /// # Errors
    ///
    /// Propagates the first validation, design, or numerical error from [`Estimate::infer`].
    pub fn infer_pointwise(&self, req: &InferenceRequest) -> SoResult<Vec<Inference>> {
        let mut out = Vec::with_capacity(self.len());
        for est in &self.inner.estimates {
            out.push(est.infer(req)?);
        }
        Ok(out)
    }

    fn cached_hc0_vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.inner
            .hc0_vcov
            .get_or_init(|| self.vcov(InferenceVcov::Hc0))
            .as_ref()
            .map(Mat::as_ref)
            .map_err(Clone::clone)
    }

    fn cached_hc0_se(&self) -> &[f64] {
        self.inner.hc0_se.get_or_init(|| {
            self.inner
                .estimates
                .iter()
                .map(|e| l2_norm(e.inner.contributions()))
                .collect()
        })
    }
}

impl HypothesisTarget for EstimateVec {
    fn param_names(&self) -> &[String] {
        self.names()
    }

    fn params(&self) -> &[f64] {
        self.values()
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        self.cached_hc0_vcov()
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn weight_kind(&self) -> WeightKind {
        WeightKind::Uniform
    }

    fn residual_df(&self) -> Option<f64> {
        None
    }

    fn is_full_rank(&self) -> bool {
        true
    }
}

impl TabularFit for EstimateVec {
    fn model_label(&self) -> String {
        "EstimateVec".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let z95 = validate_alpha_z_crit(0.05).unwrap_or(1.959_963_984_540_054);
        let ses = self.cached_hc0_se();
        let mut rows = Vec::with_capacity(self.len());
        for (j, name) in self.inner.names.iter().enumerate() {
            let est = self.inner.values[j];
            let se = ses[j];
            let (stat, p_val, ci) = if se.is_finite() && se > 0.0 {
                let z = est / se;
                let p = if z.is_finite() {
                    erfc(z.abs() * FRAC_1_SQRT_2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let hw = z95 * se;
                let lo = est - hw;
                let hi = est + hw;
                let ci = if lo.is_finite() && hi.is_finite() && lo <= hi {
                    ConfInt {
                        lower: lo,
                        upper: hi,
                        level: 0.95,
                    }
                } else {
                    ConfInt {
                        lower: est,
                        upper: est,
                        level: 0.95,
                    }
                };
                (z, p, ci)
            } else {
                (
                    0.0,
                    1.0,
                    ConfInt {
                        lower: est,
                        upper: est,
                        level: 0.95,
                    },
                )
            };
            rows.push(CoefficientRow {
                name: name.clone(),
                estimate: est,
                std_error: se,
                statistic: stat,
                p_value: p_val,
                conf_int: ci,
            });
        }
        rows
    }

    fn vcov_kind(&self) -> VcovKind {
        VcovKind::HC0
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        let n_obs = self.support_len();
        let k = self.len();
        FitDiagnostics {
            n_obs,
            df_model: k as f64,
            df_resid: n_obs.saturating_sub(k) as f64,
            log_likelihood: None,
            aic: None,
            bic: None,
            r_squared: None,
            adj_r_squared: None,
            converged: true,
            iterations: 0,
            weight_kind: WeightKind::Uniform,
            n_raw: Some(self.n_root()),
            n_active: Some(n_obs),
            n_eff: Some(n_obs as f64),
        }
    }
}

impl PostEstimable for EstimateVec {
    fn param_names(&self) -> &[String] {
        self.names()
    }

    fn param_values(&self) -> &[f64] {
        self.values()
    }

    fn param_std_errors(&self) -> &[f64] {
        self.cached_hc0_se()
    }

    fn param_vcov_row_major(&self) -> SoResult<Vec<f64>> {
        let v = self.cached_hc0_vcov()?;
        Ok(mat_to_row_major(v))
    }
}

// ============================================================================
// Internal Numerical Helpers
// ============================================================================

#[inline]
fn dot4_plain(a: &[f64], b: &[f64]) -> f64 {
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in a_chunks.iter().zip(b_chunks.iter()) {
        s0 += a0 * b0;
        s1 += a1 * b1;
        s2 += a2 * b2;
        s3 += a3 * b3;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        total += x * y;
    }
    total
}

fn quantile_r7_select_in_place(data: &mut [f64], p: f64) -> f64 {
    let n = data.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return data[0];
    }
    let h = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let (_, lo_val_ref, right) = data.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_val = *lo_val_ref;
    if lo == hi {
        return lo_val;
    }
    let mut hi_val = f64::INFINITY;
    for &v in right.iter() {
        if v.total_cmp(&hi_val).is_lt() {
            hi_val = v;
        }
    }
    let frac = h - (lo as f64);
    lo_val + frac * (hi_val - lo_val)
}

fn build_studentized_corr(
    vcov: MatRef<'_, f64>,
    std_errors: &[f64],
    was_non_psd: bool,
) -> SoResult<Mat<f64>> {
    let k = std_errors.len();
    let mut corr = Mat::<f64>::zeros(k, k);
    let tol_clamp = 64.0 * f64::EPSILON;
    for j in 0..k {
        corr[(j, j)] = 1.0;
        for l in (j + 1)..k {
            let sym = 0.5 * (vcov[(j, l)] + vcov[(l, j)]);
            let mut r = sym / (std_errors[j] * std_errors[l]);
            if !r.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "non-finite correlation entry ({j}, {l})"
                )));
            }
            if r.abs() > 1.0 {
                if r.abs() <= 1.0 + tol_clamp {
                    r = r.signum();
                } else if r.abs() > 1.0 + 1e-10 {
                    if was_non_psd {
                        return Err(SoError::NumericalInstability(format!(
                            "raw unclipped two-way CGM correlation ({j}, {l}) = {r:.6} exceeds unit bound"
                        )));
                    }
                    return Err(SoError::SingularMatrix(format!(
                        "correlation entry ({j}, {l}) = {r:.6} violates Cauchy-Schwarz bound"
                    )));
                } else {
                    r = r.clamp(-1.0, 1.0);
                }
            }
            corr[(j, l)] = r;
            corr[(l, j)] = r;
        }
    }
    Ok(corr)
}

fn factor_psd_correlation_canonical(corr: MatRef<'_, f64>) -> SoResult<(Vec<f64>, usize)> {
    let k = corr.nrows();
    let eig = SymEigSolver::factor_with_par(corr, Par::Seq)?;
    let eigs = eig.eigenvalues();
    let vecs = eig.eigenvectors();
    let lam_min = eigs.first().copied().unwrap_or(0.0);
    let lam_max = eigs.last().copied().unwrap_or(0.0);
    if !lam_min.is_finite() || !lam_max.is_finite() || lam_max <= 0.0 {
        return Err(SoError::NumericalInstability(
            "EstimateVec::simultaneous_ci: correlation eigendecomposition is invalid".to_owned(),
        ));
    }
    let indef_tol = (k as f64) * 1e-8 * lam_max.max(1.0);
    if lam_min < -indef_tol {
        return Err(SoError::NumericalInstability(format!(
            "EstimateVec::simultaneous_ci: correlation matrix is genuinely indefinite (lambda_min={lam_min:.6e})"
        )));
    }
    let keep_tol = (k as f64) * f64::EPSILON * lam_max;
    let mut kept_modes: Vec<(usize, f64)> = Vec::new();
    for m in (0..k).rev() {
        let lam = eigs[m];
        if lam > keep_tol {
            kept_modes.push((m, lam.sqrt()));
        }
    }
    if kept_modes.is_empty() {
        return Err(SoError::SingularMatrix(
            "EstimateVec::simultaneous_ci: correlation matrix has zero positive eigenvalues"
                .to_owned(),
        ));
    }

    let r = kept_modes.len();
    let mut f_data = vec![0.0_f64; k * r];
    for (col_idx, &(mode_idx, sqrt_lam)) in kept_modes.iter().enumerate() {
        // Canonicalize eigenvector sign at smallest index maximizing |u[i, m]|.
        let mut best_i = 0usize;
        let mut best_abs = -1.0_f64;
        for i in 0..k {
            let av = vecs[(i, mode_idx)].abs();
            if av > best_abs {
                best_abs = av;
                best_i = i;
            }
        }
        let sign = if vecs[(best_i, mode_idx)] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let scale = sign * sqrt_lam;
        for j in 0..k {
            f_data[j * r + col_idx] = vecs[(j, mode_idx)] * scale;
        }
    }

    // Polish each row of F to exact unit L2 norm so Var(Z_j) == 1.0.
    for j in 0..k {
        let row = &mut f_data[j * r..(j + 1) * r];
        let norm = l2_norm(row);
        if !norm.is_finite() || norm <= 0.0 {
            return Err(SoError::NumericalInstability(format!(
                "EstimateVec::simultaneous_ci: zero row norm in correlation factor at coordinate {j}"
            )));
        }
        for v in row.iter_mut() {
            *v /= norm;
        }
    }

    Ok((f_data, r))
}

fn chi2_log_sf(df: usize, w: f64, z_norm: f64, raw_p: f64) -> f64 {
    if w <= 0.0 {
        return 0.0;
    }
    if df == 1 {
        return LN_2 + log_norm_sf(z_norm);
    }
    if df == 2 {
        return -0.5 * w;
    }
    if raw_p >= f64::MIN_POSITIVE {
        return raw_p.ln();
    }
    // Tricomi-Temme asymptotic log-tail for extreme chi-squared upper tails (df >= 3).
    let a = 0.5 * (df as f64);
    let x = 0.5 * w;
    let am1 = a - 1.0;
    let inv_x = 1.0 / x;
    let series = 1.0
        + am1 * inv_x
        + (am1 * (a - 2.0)) * (inv_x * inv_x)
        + (am1 * (a - 2.0) * (a - 3.0)) * (inv_x * inv_x * inv_x);
    let base = am1 * x.ln() - x - lgamma(a);
    if series.is_finite() && series > 0.0 {
        base + series.ln()
    } else {
        base
    }
}

fn resolve_multivariate_hac_bandwidth(
    unit_cols: &[Vec<f64>],
    t_periods: usize,
    spec: HacSpec,
) -> SoResult<(f64, usize)> {
    if unit_cols.is_empty() {
        return Ok((0.0, 0));
    }
    let tf = t_periods as f64;
    match spec.bandwidth {
        HacBandwidth::AutoAndrews1991 => {
            if t_periods < 3 {
                return Err(SoError::InsufficientObservations {
                    context: "AutoAndrews1991 requires at least 3 time periods".to_owned(),
                    required: 3,
                    actual: t_periods,
                });
            }
            let alpha_hat = if unit_cols.len() == 1 {
                let col = &unit_cols[0];
                let prev = &col[..t_periods - 1];
                let curr = &col[1..];
                let mean_prev = accurate_mean(prev)?;
                let mean_curr = accurate_mean(curr)?;
                let mut s_xx = NeumaierSum::new();
                let mut s_xy = NeumaierSum::new();
                for (&p, &c) in prev.iter().zip(curr.iter()) {
                    let dp = p - mean_prev;
                    let dc = c - mean_curr;
                    s_xx.add(dp * dp);
                    s_xy.add(dc * dp);
                }
                let sxx = s_xx.sum();
                if sxx == 0.0 {
                    return Ok((0.0, 0));
                }
                let rho = s_xy.sum() / sxx;
                if !rho.is_finite() || rho.abs() >= 1.0 - 1e-6 {
                    return Err(SoError::NumericalInstability(format!(
                        "Andrews AR(1) automatic HAC bandwidth encountered unit-root/explosive autocorrelation |rho|={:.6} >= 1; stationarity violated or specify FixedLags",
                        rho.abs()
                    )));
                }
                if rho == 0.0 {
                    return Ok((0.0, 0));
                }
                let rho2 = rho * rho;
                match spec.kernel {
                    HacKernel::Bartlett => {
                        let om_r2 = 1.0 - rho2;
                        (4.0 * rho2) / (om_r2 * om_r2)
                    }
                    HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                        let om_r = 1.0 - rho;
                        (4.0 * rho2) / om_r.powi(4)
                    }
                }
            } else {
                let mut num_acc = NeumaierSum::new();
                let mut den_acc = NeumaierSum::new();
                for col in unit_cols {
                    let prev = &col[..t_periods - 1];
                    let curr = &col[1..];
                    let mean_prev = accurate_mean(prev)?;
                    let mean_curr = accurate_mean(curr)?;
                    let mut s_xx = NeumaierSum::new();
                    let mut s_xy = NeumaierSum::new();
                    for (&p, &c) in prev.iter().zip(curr.iter()) {
                        let dp = p - mean_prev;
                        let dc = c - mean_curr;
                        s_xx.add(dp * dp);
                        s_xy.add(dc * dp);
                    }
                    let sxx = s_xx.sum();
                    if sxx == 0.0 {
                        continue;
                    }
                    let rho = s_xy.sum() / sxx;
                    if !rho.is_finite() || rho.abs() >= 1.0 - 1e-6 {
                        return Err(SoError::NumericalInstability(format!(
                            "Andrews AR(1) automatic HAC bandwidth encountered unit-root/explosive autocorrelation |rho|={:.6} >= 1; stationarity violated or specify FixedLags",
                            rho.abs()
                        )));
                    }
                    let intercept = mean_curr - rho * mean_prev;
                    let mut sse = NeumaierSum::new();
                    for (&p, &c) in prev.iter().zip(curr.iter()) {
                        let r = c - (intercept + rho * p);
                        sse.add(r * r);
                    }
                    let sigma2 = sse.sum() / ((t_periods - 1) as f64);
                    let om_r = 1.0 - rho;
                    let d_j = (sigma2 * sigma2) / om_r.powi(4);
                    if !d_j.is_finite() || d_j == 0.0 {
                        continue;
                    }
                    let rho2 = rho * rho;
                    let alpha_j = match spec.kernel {
                        HacKernel::Bartlett => {
                            let om_r2 = 1.0 - rho2;
                            (4.0 * rho2) / (om_r2 * om_r2)
                        }
                        HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                            (4.0 * rho2) / om_r.powi(4)
                        }
                    };
                    den_acc.add(d_j);
                    num_acc.add(d_j * alpha_j);
                }
                let den = den_acc.sum();
                let num = num_acc.sum();
                if den <= 0.0 || num == 0.0 {
                    return Ok((0.0, 0));
                }
                num / den
            };
            let bw = match spec.kernel {
                HacKernel::Bartlett => 1.1447 * (alpha_hat * tf).cbrt(),
                HacKernel::Parzen => 2.6614 * (alpha_hat * tf).powf(0.2),
                HacKernel::QuadraticSpectral => 1.3221 * (alpha_hat * tf).powf(0.2),
            };
            if !bw.is_finite() || bw < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "Andrews AR(1) automatic HAC bandwidth produced invalid value {bw}"
                )));
            }
            if bw <= 0.0 {
                Ok((0.0, 0))
            } else {
                let max_lag = match spec.kernel {
                    HacKernel::QuadraticSpectral => t_periods - 1,
                    HacKernel::Bartlett | HacKernel::Parzen => floor_cap_lag(bw, t_periods - 1),
                };
                Ok((bw, max_lag))
            }
        }
        HacBandwidth::AutoNeweyWest1994 => {
            if t_periods < 3 {
                return Err(SoError::InsufficientObservations {
                    context: "AutoNeweyWest1994 requires at least 3 time periods".to_owned(),
                    required: 3,
                    actual: t_periods,
                });
            }
            let m_rate = match spec.kernel {
                HacKernel::Bartlett => 2.0 / 9.0,
                HacKernel::Parzen => 4.0 / 25.0,
                HacKernel::QuadraticSpectral => 2.0 / 25.0,
            };
            let m_prelim_f = (4.0 * (tf / 100.0).powf(m_rate)).floor();
            let m_prelim = if m_prelim_f >= (t_periods - 1) as f64 {
                t_periods - 1
            } else {
                m_prelim_f.max(0.0) as usize
            };

            let mut sig0_acc = NeumaierSum::new();
            for col in unit_cols {
                sig0_acc.add(compensated_dot(col, col)?);
            }
            let sig0 = sig0_acc.sum() / tf;
            if !sig0.is_finite() {
                return Err(SoError::NumericalInstability(
                    "Newey-West (1994) preliminary variance sig0 overflowed".to_owned(),
                ));
            }
            if sig0 == 0.0 {
                return Ok((0.0, 0));
            }

            let mut s0_acc = NeumaierSum::new();
            s0_acc.add(sig0);
            let mut sq_acc = NeumaierSum::new();
            for lag in 1..=m_prelim {
                let mut g_acc = NeumaierSum::new();
                for col in unit_cols {
                    g_acc.add(compensated_dot(&col[lag..], &col[..t_periods - lag])?);
                }
                let sig_j = g_acc.sum() / tf;
                s0_acc.add(2.0 * sig_j);
                let j_f = lag as f64;
                match spec.kernel {
                    HacKernel::Bartlett => sq_acc.add(2.0 * j_f * sig_j),
                    HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                        sq_acc.add(2.0 * j_f * j_f * sig_j);
                    }
                }
            }
            let s0 = s0_acc.sum();
            if !s0.is_finite() || s0.abs() <= 1e-15 * sig0 {
                return Err(SoError::NumericalInstability(
                    "Newey-West (1994) preliminary spectral sum s0 collapsed near zero".to_owned(),
                ));
            }
            let ratio = sq_acc.sum() / s0;
            let bw_raw = match spec.kernel {
                HacKernel::Bartlett => 1.1447 * (ratio * ratio * tf).cbrt(),
                HacKernel::Parzen => 2.6614 * (ratio * ratio * tf).powf(0.2),
                HacKernel::QuadraticSpectral => 1.3221 * (ratio * ratio * tf).powf(0.2),
            };
            if !bw_raw.is_finite() || bw_raw < 0.0 {
                return Err(SoError::NumericalInstability(format!(
                    "Newey-West (1994) automatic HAC bandwidth produced invalid value {bw_raw}"
                )));
            }
            match spec.kernel {
                HacKernel::Bartlett => {
                    let lags_nw = floor_cap_lag(bw_raw, t_periods - 1);
                    if lags_nw == 0 {
                        Ok((0.0, 0))
                    } else {
                        Ok(((lags_nw + 1) as f64, lags_nw))
                    }
                }
                HacKernel::Parzen => {
                    if bw_raw <= 0.0 {
                        Ok((0.0, 0))
                    } else {
                        Ok((bw_raw, floor_cap_lag(bw_raw, t_periods - 1)))
                    }
                }
                HacKernel::QuadraticSpectral => {
                    if bw_raw <= 0.0 {
                        Ok((0.0, 0))
                    } else {
                        Ok((bw_raw, t_periods - 1))
                    }
                }
            }
        }
        HacBandwidth::FixedLags(_) | HacBandwidth::FixedBandwidth(_) => Ok((0.0, 0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample::Sample;
    use so_core::etable;
    use so_special::norm_isf;

    fn make_two_way_fixture(
        n: usize,
        g1: usize,
        g2: usize,
    ) -> (Sample, Estimate, Estimate, Estimate) {
        let mut rng = SoRng::seed(2026);
        let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 1).collect();
        let c1: Vec<i64> = (0..n).map(|i| (i % g1) as i64).collect();
        let c2: Vec<i64> = (0..n).map(|i| ((i * 7 + i / g1) % g2) as i64).collect();
        let sample = Sample::new(&ids, Some(&c1))
            .expect("sample")
            .with_second_cluster(&c2)
            .expect("second cluster");
        let rows = sample.rows();
        let scale = 1.0 / (n as f64);
        let u1: Vec<f64> = (0..g1).map(|_| 0.4 * rng.standard_normal()).collect();
        let u2: Vec<f64> = (0..g2).map(|_| 0.35 * rng.standard_normal()).collect();
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        for i in 0..n {
            let g1i = c1[i] as usize;
            let g2i = c2[i] as usize;
            let e = rng.standard_normal();
            a.push((u1[g1i] + u2[g2i] + e) * scale);
            b.push((0.5 * u1[g1i] - 0.3 * u2[g2i] + 0.8 * rng.standard_normal()) * scale);
            c.push((0.2 * u1[g1i] + 0.6 * u2[g2i] + 0.7 * rng.standard_normal()) * scale);
        }
        let e0 = Estimate::from_contributions(&rows, 1.25, &a, "e0").expect("e0");
        let e1 = Estimate::from_contributions(&rows, -0.5, &b, "e1").expect("e1");
        let e2 = Estimate::from_contributions(&rows, 2.1, &c, "e2").expect("e2");
        (sample, e0, e1, e2)
    }

    #[test]
    fn nested_two_way_cluster_zero_ulp_cancellation_and_relabeling_invariance() {
        // Construct c1 strictly nested inside c2 (every c1 cluster lies inside one c2 cluster)
        // with ||V_1|| ~= 10^16 * ||V_2|| so plain (v1 + v2) - v12 would lose all precision of V_2!
        let n = 16usize;
        let ids: Vec<i64> = (0..n).map(|i| (i as i64) + 100).collect();
        // 4 c2 clusters (each size 4), 8 c1 clusters (each size 2, nested inside c2).
        let c2: Vec<i64> = (0..n).map(|i| (i / 4) as i64).collect();
        let c1: Vec<i64> = (0..n).map(|i| (i / 2) as i64).collect();

        // Within each c2 block of 4 rows (two c1 pairs of 2):
        // pair A sums to +1e8 + eps_g, pair B sums to -1e8 + eps_g ->
        //   V_1 = sum_pair (pair_sum)^2 ~= 8 * 1e16
        //   V_2 = sum_block (2 * eps_g)^2 = O(1)
        //   V_12 = V_1 exactly (nested), so V_1 + V_2 - V_12 == V_2!
        let big = 1.0e8_f64;
        let eps = [0.75_f64, -0.5, 1.25, -1.5];
        let mut contrib0 = Vec::with_capacity(n);
        let mut contrib1 = Vec::with_capacity(n);
        for g2 in 0..4 {
            let e0 = eps[g2];
            let e1 = -0.5 * eps[(g2 + 1) % 4];
            // Pair A (c1 = 2*g2): sum = +big + e0
            contrib0.push(0.5 * big + e0);
            contrib0.push(0.5 * big);
            contrib1.push(-0.5 * big + e1);
            contrib1.push(-0.5 * big);
            // Pair B (c1 = 2*g2 + 1): sum = -big + e0
            contrib0.push(-0.5 * big + e0);
            contrib0.push(-0.5 * big);
            contrib1.push(0.5 * big + e1);
            contrib1.push(0.5 * big);
        }

        let s_tw = Sample::new(&ids, Some(&c1))
            .expect("sample")
            .with_second_cluster(&c2)
            .expect("with_second_cluster");
        let s_c2 = Sample::new(&ids, Some(&c2)).expect("c2 sample");

        let e0_tw = Estimate::from_contributions(&s_tw.rows(), 1.0, &contrib0, "x0").expect("e0");
        let e1_tw = Estimate::from_contributions(&s_tw.rows(), 2.0, &contrib1, "x1").expect("e1");
        let e0_c2 =
            Estimate::from_contributions(&s_c2.rows(), 1.0, &contrib0, "x0").expect("e0_c2");
        let e1_c2 =
            Estimate::from_contributions(&s_c2.rows(), 2.0, &contrib1, "x1").expect("e1_c2");

        let se_tw = e0_tw
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("tw infer")
            .std_error
            .expect("se_tw");
        let se_c2 = e0_c2
            .infer(&InferenceRequest::new(InferenceVcov::Cr0))
            .expect("c2 infer")
            .std_error
            .expect("se_c2");
        assert!(
            (se_tw - se_c2).abs() <= 2.0 * f64::EPSILON * se_c2.max(1.0),
            "nested CGM 1D SE drift: se_tw={se_tw:.17e}, se_c2={se_c2:.17e}"
        );

        let vec_tw = EstimateVec::new(vec![e0_tw.clone(), e1_tw.clone()]).expect("vec_tw");
        let vec_c2 = EstimateVec::new(vec![e0_c2, e1_c2]).expect("vec_c2");
        let v_tw = vec_tw.vcov(InferenceVcov::TwoWayCluster).expect("v_tw");
        let v_c2 = vec_c2.vcov(InferenceVcov::Cr0).expect("v_c2");
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (v_tw[(i, j)] - v_c2[(i, j)]).abs()
                        <= 4.0 * f64::EPSILON * v_c2[(i, j)].abs().max(1.0),
                    "nested CGM VCOV[{i},{j}] drift: got={:.17e}, expected={:.17e}",
                    v_tw[(i, j)],
                    v_c2[(i, j)]
                );
            }
        }

        // Bijective relabeling invariance (0-ULP bit-identical).
        let c1_relabel: Vec<i64> = c1.iter().map(|&g| -997 * g + 42_001).collect();
        let c2_relabel: Vec<i64> = c2.iter().map(|&g| 131_071 * g - 77).collect();
        let s_rel = Sample::new(&ids, Some(&c1_relabel))
            .expect("rel sample")
            .with_second_cluster(&c2_relabel)
            .expect("rel c2");
        let e0_rel =
            Estimate::from_contributions(&s_rel.rows(), 1.0, &contrib0, "x0").expect("e0_rel");
        let e1_rel =
            Estimate::from_contributions(&s_rel.rows(), 2.0, &contrib1, "x1").expect("e1_rel");
        let se_rel = e0_rel
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("rel infer")
            .std_error
            .expect("se_rel");
        assert_eq!(se_tw.to_bits(), se_rel.to_bits());
        let v_rel = EstimateVec::new(vec![e0_rel, e1_rel])
            .expect("vec_rel")
            .vcov(InferenceVcov::TwoWayCluster)
            .expect("v_rel");
        for i in 0..2 {
            for j in 0..2 {
                assert_eq!(v_tw[(i, j)].to_bits(), v_rel[(i, j)].to_bits());
            }
        }
    }

    #[test]
    fn non_psd_two_way_cluster_policies_clip_raw_and_reject() {
        // 2x2 grid with alternating signs (+1, -1, -1, +1) has:
        //   c1 sums: [0, 0] -> V_1 = 0
        //   c2 sums: [0, 0] -> V_2 = 0
        //   inter sums: [+1, -1, -1, +1] -> V_12 = 4 -> raw CGM = 0 + 0 - 4 = -4 < 0!
        let ids = [1_i64, 2, 3, 4];
        let c1 = [0_i64, 0, 1, 1];
        let c2 = [0_i64, 1, 0, 1];
        let sample = Sample::new(&ids, Some(&c1))
            .expect("sample")
            .with_second_cluster(&c2)
            .expect("c2");
        let rows = sample.rows();
        let e_neg = Estimate::from_contributions(&rows, 1.0, &[1.0, -1.0, -1.0, 1.0], "neg")
            .expect("e_neg");
        let e_pos = Estimate::from_contributions(&rows, 2.0, &[1.0, 1.0, -1.0, -1.0], "pos")
            .expect("e_pos");

        // 1D ClipZero floors negative variance to 0.0 (Degenerate + diagnostic).
        let inf_clip = e_neg
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("clip 1d");
        assert_eq!(inf_clip.status, InferenceStatus::Degenerate);
        assert_eq!(inf_clip.std_error, Some(0.0));
        assert!(inf_clip.diagnostics.iter().any(|d| d.contains("negative")));

        // 1D RawUnclipped and StrictReject fail closed with NumericalInstability.
        for pol in [TwoWayPsdPolicy::RawUnclipped, TwoWayPsdPolicy::StrictReject] {
            let err = e_neg
                .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster).with_psd_policy(pol));
            assert!(matches!(err, Err(SoError::NumericalInstability(_))));
        }

        // 2x2 joint VCOV with one positive and one negative eigenvalue.
        let vec = EstimateVec::new(vec![e_pos, e_neg]).expect("vec");
        let rep_raw = vec
            .vcov_with_policy(InferenceVcov::TwoWayCluster, TwoWayPsdPolicy::RawUnclipped)
            .expect("raw");
        assert!(rep_raw.was_non_psd);
        assert!(!rep_raw.was_psd_clipped);
        assert!((rep_raw.vcov[(1, 1)] - (-4.0)).abs() < 1e-12);

        let rep_clip = vec
            .vcov_with_policy(InferenceVcov::TwoWayCluster, TwoWayPsdPolicy::ClipZero)
            .expect("clip");
        assert!(rep_clip.was_non_psd);
        assert!(rep_clip.was_psd_clipped);
        assert!(rep_clip.vcov[(1, 1)] >= -1e-14);
        assert!(!rep_clip.diagnostics.is_empty());

        let err_strict =
            vec.vcov_with_policy(InferenceVcov::TwoWayCluster, TwoWayPsdPolicy::StrictReject);
        assert!(matches!(err_strict, Err(SoError::NumericalInstability(_))));

        // joint_wald under RawUnclipped returns NumericalInstability (not SingularMatrix).
        let req_raw = InferenceRequest::new(InferenceVcov::TwoWayCluster)
            .with_psd_policy(TwoWayPsdPolicy::RawUnclipped);
        assert!(matches!(
            vec.joint_wald(&req_raw, None),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn estimate_vec_joint_wald_contrasts_traits_and_singular_handling() {
        let (_sample, e0, e1, e2) = make_two_way_fixture(120, 12, 10);
        let ev = EstimateVec::new(vec![e0.clone(), e1.clone(), e2.clone()])
            .expect("ev")
            .with_names(vec!["a".to_owned(), "b".to_owned(), "c".to_owned()])
            .expect("names");

        // Joint Wald under HC0, CR0, TwoWayCluster.
        for vcov in [
            InferenceVcov::Hc0,
            InferenceVcov::Cr0,
            InferenceVcov::TwoWayCluster,
        ] {
            let req = InferenceRequest::new(vcov);
            let wald = ev.joint_wald(&req, None).expect("wald");
            assert_eq!(wald.status, InferenceStatus::Ok);
            assert_eq!(wald.df, 3);
            assert!(wald.statistic.expect("stat") > 0.0);
            assert!(wald.p_value.expect("p") >= 0.0 && wald.p_value.expect("p") <= 1.0);
        }

        // Linear contrast [1, 0, -1] matches e0.try_sub(&e2) identically!
        let lc = ev
            .linear_contrast(&[1.0, 0.0, -1.0], Some("a - c"))
            .expect("lc");
        let diff = e0.try_sub(&e2).expect("diff");
        assert!((lc.value() - diff.value()).abs() < 1e-14);
        let se_lc = lc
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("lc inf")
            .std_error
            .expect("se_lc");
        let se_diff = diff
            .infer(&InferenceRequest::new(InferenceVcov::TwoWayCluster))
            .expect("diff inf")
            .std_error
            .expect("se_diff");
        assert!((se_lc - se_diff).abs() <= 1e-14 * se_diff.max(1.0));

        // Collinear EstimateVec [e0, e1, e0 - e1]: joint_wald fails with SingularMatrix,
        // while simultaneous_ci SUCCEEDS via PSD eigen-factor path!
        let e0_m_e1 = e0.try_sub(&e1).expect("e0-e1");
        let singular_vec =
            EstimateVec::new(vec![e0.clone(), e1.clone(), e0_m_e1]).expect("singular");
        assert!(matches!(
            singular_vec.joint_wald(&InferenceRequest::new(InferenceVcov::Hc0), None),
            Err(SoError::SingularMatrix(_))
        ));
        let sim_sing = singular_vec
            .simultaneous_ci(&InferenceRequest::new(InferenceVcov::Hc0), 5_000, 77)
            .expect("simultaneous_ci succeeds on rank-2 PSD correlation");
        assert_eq!(sim_sing.status, InferenceStatus::Ok);
        assert_eq!(sim_sing.correlation_rank, Some(2));

        // Degenerate [e0, 0 * e1]: joint_wald fails with SingularMatrix.
        let zero_est = e1.try_mul_const(0.0).expect("zero");
        let deg_vec = EstimateVec::new(vec![e0, zero_est]).expect("deg");
        assert!(matches!(
            deg_vec.joint_wald(&InferenceRequest::new(InferenceVcov::Hc0), None),
            Err(SoError::SingularMatrix(_))
        ));

        // Traits: PostEstimable + HypothesisTarget + TabularFit (`etable`).
        assert_eq!(PostEstimable::param_names(&ev), &["a", "b", "c"]);
        assert_eq!(HypothesisTarget::param_names(&ev), &["a", "b", "c"]);
        assert_eq!(ev.param_values().len(), 3);
        assert_eq!(ev.param_std_errors().len(), 3);
        assert_eq!(ev.param_vcov_row_major().expect("vcov rm").len(), 9);
        let tbl = etable(&[&ev]).expect("etable");
        assert!(tbl.to_console().contains("EstimateVec"));
    }

    #[test]
    fn simultaneous_ci_analytical_bounds_sidak_perfect_corr_and_determinism() {
        // 1. Orthogonal identity R = I_4 (disjoint unit blocks): c* ~= Sidak quantile.
        let k = 4usize;
        let block = 40usize;
        let n = k * block;
        let ids: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None).expect("sample");
        let rows = sample.rows();
        let mut rng = SoRng::seed(123);
        let mut ests = Vec::with_capacity(k);
        for j in 0..k {
            let mut c = vec![0.0_f64; n];
            for i in (j * block)..((j + 1) * block) {
                c[i] = rng.standard_normal() / (block as f64);
            }
            ests.push(Estimate::from_contributions(&rows, 0.5, &c, format!("o{j}")).expect("e"));
        }
        let ortho = EstimateVec::new(ests).expect("ortho");
        let cfg = SimultaneousCiConfig::builder()
            .with_vcov(InferenceVcov::Hc0)
            .with_alpha(0.05)
            .with_n_draws(50_000)
            .with_seed(999)
            .build()
            .expect("cfg");
        let res1 = ortho.simultaneous_ci_with_config(&cfg).expect("sim1");
        let res2 = ortho.simultaneous_ci_with_config(&cfg).expect("sim2");
        let c1 = res1.crit_value.expect("c1");
        let c2 = res2.crit_value.expect("c2");
        assert_eq!(c1.to_bits(), c2.to_bits());
        assert!(c1 >= res1.pointwise_crit_value - 0.01);
        assert!(c1 <= res1.bonferroni_crit_value + 0.01);

        let sidak_p = 0.5 * (1.0 - (1.0 - 0.05_f64).powf(1.0 / (k as f64)));
        let sidak_crit = norm_isf(sidak_p);
        assert!(
            (c1 - sidak_crit).abs() <= 0.015,
            "orthogonal sup-t vs Sidak: got={c1:.5}, expected={sidak_crit:.5}"
        );

        // 2. Perfect correlation R = 1*1^T (scaled copies of same Estimate): c* ~= z_{alpha/2}.
        let base = ortho.get(0).expect("base").clone();
        let copy1 = base.try_mul_const(2.0).expect("copy1");
        let copy2 = base.try_mul_const(-0.5).expect("copy2");
        let perf = EstimateVec::new(vec![base, copy1, copy2]).expect("perf");
        let res_perf = perf.simultaneous_ci_with_config(&cfg).expect("sim_perf");
        assert_eq!(res_perf.correlation_rank, Some(1));
        let c_perf = res_perf.crit_value.expect("c_perf");
        assert!(
            (c_perf - res_perf.pointwise_crit_value).abs() <= 0.015,
            "perfect-corr sup-t vs pointwise z: got={c_perf:.5}, expected={:.5}",
            res_perf.pointwise_crit_value
        );
    }

    #[test]
    fn estimate_vec_hac_k1_matches_scalar_auto_bandwidths() {
        let t = 80usize;
        let ids: Vec<i64> = (0..t).map(|i| i as i64).collect();
        let sample = Sample::new(&ids, None)
            .expect("sample")
            .with_time_axis(&ids)
            .expect("ts");
        let mut rng = SoRng::seed(314);
        let mut c = Vec::with_capacity(t);
        let mut state = 0.0_f64;
        for _ in 0..t {
            state = 0.55 * state + rng.standard_normal();
            c.push(state / (t as f64));
        }
        let est = Estimate::from_contributions(&sample.rows(), 1.0, &c, "ar1").expect("est");
        let ev = EstimateVec::new(vec![est.clone()]).expect("ev");
        for spec in [
            HacSpec::newey_west(4),
            HacSpec::newey_west_auto(),
            HacSpec::andrews(HacKernel::Bartlett),
            HacSpec::andrews(HacKernel::QuadraticSpectral),
        ] {
            let vcov_k = InferenceVcov::Hac(spec);
            let se_scalar = est
                .infer(&InferenceRequest::new(vcov_k))
                .expect("scalar")
                .std_error
                .expect("se");
            let v_joint = ev.vcov(vcov_k).expect("joint")[(0, 0)].sqrt();
            assert!(
                (se_scalar - v_joint).abs() <= 1e-13 * se_scalar.max(1.0),
                "HAC k=1 parity failed for {spec:?}: scalar={se_scalar:.17e}, joint={v_joint:.17e}"
            );
        }
    }
}
