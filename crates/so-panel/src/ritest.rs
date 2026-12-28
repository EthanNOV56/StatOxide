//! Fast $O(B \cdot n_{\text{act}})$ Frisch–Waugh–Lovell (FWL) randomization inference
//! (`ritest`) for linear OLS / WLS and multi-way High-Dimensional Fixed-Effects panel models.
//!
//! Implements Young (2019) randomization-$c$ ([`RiStatKind::Coef`]) and studentized
//! randomization-$t$ ([`RiStatKind::TStat`]) permutation tests for sharp linear hypotheses
//! $H_0: \beta_d = \beta_{d,0}$ under four experimental assignment designs
//! ([`RiPermutationScheme`]):
//!
//! - [`RiPermutationScheme::Unrestricted`]: free permutation across all active rows.
//! - [`RiPermutationScheme::WithinStrata`]: independent permutation within each stratum
//!   (with a zero-HDFE-pass fast path for uniform 1-way FE models whose stratum partition
//!   refines the absorbed fixed effect).
//! - [`RiPermutationScheme::Cluster`]: whole-cluster permutation of cluster-constant
//!   treatment assignments.
//! - [`RiPermutationScheme::WithinStrataAndCluster`]: whole-cluster permutation nested
//!   within strata.
//!
//! After a single setup factorization computing the $W$-orthonormal control basis $Q_{-d}$
//! and null-imposed residualized outcome $e_y = M_{[X_{-d}, D_{\text{fe}}], W}(y - \beta_{d,0} d)$,
//! every permutation draw $b \in \{0, \dots, B - 1\}$ is driven by a counter-keyed
//! [`SoRng::replicate_stream`] so single-threaded (`1T`) and multi-threaded (`4T`) Rayon
//! runs produce bit-identical statistics, draws, and finite-sample $p$-values.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    HacKernel, MissingPolicy, SoError, SoResult, SoRng, WeightKind, Weights, validate_positive,
};
use so_dist::{Beta, ContinuousDist};
use so_infer::hac_kernel_weight;
use so_linalg::{
    ColPivQrSolver, EquilibratedLu, HdfeResult, HdfeSpec, L2NormAccumulator, Mat, MatRef,
    PrevalidatedMat, SymEigSolver, dot, inf_norm, l2_norm, mat_axpy_in_place, mat_mul, mat_mul_t,
    mat_vec_mul_into, ordered_q_columns, pow2_exponent, scale_by_pow2_exp, symmetrize,
};

use crate::panel::{FeOlsConfig, PanelVcovSpec};
use crate::utils::{
    equilibrate_active_weights_for_panel, exact_pow2_scale, safe_gram_xtx, validate_alpha,
    validate_panel_vcov_for_absorbed_fe, validate_panel_vcov_for_weights,
};

/// Domain-separation tag for counter-keyed [`SoRng::replicate_stream`] permutation draws.
const RITEST_DOMAIN_TAG: u64 = 0x5249_5445_5354_3031;

/// Minimum allowed permutation replication count (`B >= 19` guarantees resolution `<= 0.05`).
const MIN_RITEST_REPS: usize = 19;

/// Relative residual norm cutoff for degenerate permutation draws:
/// $(e_d^{(b)})^\top W e_d^{(b)} \le 10^{-24} \|d\|_W^2 \iff \|W^{1/2} e_d^{(b)}\|_2 \le 10^{-12} \|W^{1/2} d\|_2$.
const DEGENERATE_NORM_REL_TOL: f64 = 1e-12;

/// Number of permuted columns processed per HDFE demeaning batch.
const HDFE_BATCH_SIZE: usize = 128;

const fn default_ritest_missing() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Experimental randomization / permutation assignment design for [`ritest_feols`] and [`ritest_ols`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RiPermutationScheme {
    /// Permute treatment values freely across all active observations.
    #[default]
    Unrestricted,
    /// Permute treatment values independently within each stratum.
    WithinStrata {
        /// Stratum identifiers aligned with input rows (length `n_obs_input`).
        strata: Vec<usize>,
    },
    /// Permute cluster-constant treatment values across whole clusters.
    Cluster {
        /// Cluster identifiers aligned with input rows (length `n_obs_input`).
        clusters: Vec<usize>,
    },
    /// Permute cluster-constant treatment values across whole clusters nested within strata.
    WithinStrataAndCluster {
        /// Stratum identifiers aligned with input rows (length `n_obs_input`).
        strata: Vec<usize>,
        /// Cluster identifiers aligned with input rows (length `n_obs_input`).
        clusters: Vec<usize>,
    },
}

/// Test statistic family evaluated for the observed sample and each permutation replication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum RiStatKind {
    /// Randomization-$c$: unstudentized coefficient contrast $\hat{\beta}_d - \beta_{d,0}$.
    Coef,
    /// Studentized randomization-$t$: $(\hat{\beta}_d - \beta_{d,0}) / \widehat{\mathrm{SE}}(\hat{\beta}_d)$.
    #[default]
    TStat,
}

/// Configuration for [`ritest_feols`] and [`ritest_ols`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiTestConfig {
    /// Zero-based column index of the permuted target treatment regressor $d$ in $X$.
    pub target_col: usize,
    /// Sharp null value $\beta_{d,0}$ under $H_0: \beta_d = \beta_{d,0}$ (default `0.0`).
    pub null_value: f64,
    /// Number of Monte Carlo permutations $B$ (default `999`; must be `>= 19`).
    pub n_reps: usize,
    /// Deterministic 64-bit seed passed to [`SoRng::replicate_stream`] (default `0`).
    pub seed: u64,
    /// Randomization permutation design (default [`RiPermutationScheme::Unrestricted`]).
    pub scheme: RiPermutationScheme,
    /// Test statistic family (`Coef` or `TStat`; default [`RiStatKind::TStat`]).
    pub stat_kind: RiStatKind,
    /// Covariance specification used when `stat_kind == RiStatKind::TStat` (default `Homoskedastic`).
    pub vcov: PanelVcovSpec,
    /// Typed observation weights (`Uniform`, `Analytic`, or `Sampling`; refuses `Frequency`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; default `Raise`, refuses `Propagate`).
    #[serde(default = "default_ritest_missing")]
    pub missing: MissingPolicy,
    /// Iteratively prune singleton fixed-effect observations (Correia 2015; default `true`).
    pub drop_singletons: bool,
    /// Exclude fixed effects strictly nested inside clustering dimensions from cluster SSC DOF
    /// (matches `fixest` / `FeOlsModel`; default `true`).
    pub nested_fe_dof_adjust: bool,
    /// Relative convergence tolerance for HDFE CG alternating projections (default `1e-10`).
    pub hdfe_tol: f64,
    /// Maximum CG iterations per demeaned column (default `10_000`).
    pub hdfe_max_iter: usize,
    /// Significance level $\alpha \in (0, 1)$ for the Monte Carlo $p$-value confidence interval
    /// (default `0.05`).
    pub alpha: f64,
    /// Whether to retain the valid permutation test-statistic draws in [`RiTestResult::draws`]
    /// (default `false`).
    pub store_draws: bool,
}

impl Default for RiTestConfig {
    fn default() -> Self {
        Self {
            target_col: 0,
            null_value: 0.0,
            n_reps: 999,
            seed: 0,
            scheme: RiPermutationScheme::Unrestricted,
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::Homoskedastic,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            drop_singletons: true,
            nested_fe_dof_adjust: true,
            hdfe_tol: 1e-10,
            hdfe_max_iter: 10_000,
            alpha: 0.05,
            store_draws: false,
        }
    }
}

impl RiTestConfig {
    /// Construct a [`RiTestConfig`] inheriting covariance, weight, missing-value, HDFE,
    /// and significance-level settings from an existing [`FeOlsConfig`].
    #[must_use]
    pub fn from_feols_config(feols: &FeOlsConfig, target_col: usize) -> Self {
        Self {
            target_col,
            vcov: feols.vcov.clone(),
            weights: feols.weights.clone(),
            missing: feols.missing,
            drop_singletons: feols.drop_singletons,
            nested_fe_dof_adjust: feols.nested_fe_dof_adjust,
            hdfe_tol: feols.hdfe_tol,
            hdfe_max_iter: feols.hdfe_max_iter,
            alpha: feols.alpha,
            ..Self::default()
        }
    }

    fn validate_scalar_params(&self) -> SoResult<()> {
        self.missing.validate_for_estimation("ritest")?;
        if self.weights.kind() == WeightKind::Frequency {
            return Err(SoError::UnsupportedOperation(
                "ritest does not support compressed Weights::Frequency (fweight) because permuting \
                 compressed rows alters effective observation multiplicity; expand to unit rows or \
                 use Uniform, Analytic, or Sampling weights"
                    .to_owned(),
            ));
        }
        if self.n_reps < MIN_RITEST_REPS {
            return Err(SoError::InvalidInput(format!(
                "ritest requires n_reps >= {MIN_RITEST_REPS}, got {}",
                self.n_reps
            )));
        }
        if !self.null_value.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "null_value".to_owned(),
                index: 0,
            });
        }
        validate_alpha(self.alpha)?;
        validate_positive("RiTestConfig::hdfe_tol", self.hdfe_tol)?;
        if self.hdfe_max_iter == 0 {
            return Err(SoError::InvalidInput(
                "RiTestConfig::hdfe_max_iter must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Result of randomization inference returned by [`ritest_feols`] and [`ritest_ols`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiTestResult {
    /// Observed test statistic $T_{\text{obs}}$ ($\hat{\beta}_d - \beta_{d,0}$ for [`RiStatKind::Coef`],
    /// or $(\hat{\beta}_d - \beta_{d,0}) / \widehat{\mathrm{SE}}(\hat{\beta}_d)$ for [`RiStatKind::TStat`]).
    pub observed_stat: f64,
    /// Observed point estimate $\hat{\beta}_d$ from the unpermuted sample.
    pub observed_coef: f64,
    /// Two-sided tie-safe finite-sample randomization $p$-value $(1 + c) / (B_{\text{valid}} + 1)$.
    pub p_value: f64,
    /// Monte Carlo standard error $\sqrt{\hat{p}(1 - \hat{p}) / (B_{\text{valid}} + 1)}$.
    pub mc_se: f64,
    /// Exact Clopper–Pearson two-sided $(1 - \alpha)$ confidence interval for the true permutation
    /// $p$-value, clamped to `[0.0, 1.0]`.
    pub p_value_ci: (f64, f64),
    /// Number of permutation replications requested (`config.n_reps`).
    pub n_reps_requested: usize,
    /// Number of non-degenerate permutation replications retained ($B_{\text{valid}}$).
    pub n_reps_valid: usize,
    /// Number of degenerate permutation draws skipped (`n_reps_requested - n_reps_valid`).
    pub n_degenerate_skipped: usize,
    /// Test statistic family evaluated.
    pub stat_kind: RiStatKind,
    /// Sharp null value $\beta_{d,0}$ tested under $H_0: \beta_d = \beta_{d,0}$.
    pub null_value: f64,
    /// Valid permutation test-statistic draws in deterministic replication order
    /// (`Some(vec)` of length `n_reps_valid` when `config.store_draws == true`, else `None`).
    pub draws: Option<Vec<f64>>,
}

/// Power-of-two equilibration of `Analytic` / `Sampling` weights prior to HDFE preparation,
/// preserving exact 0-ULP invariance under power-of-two weight rescaling (`w -> 8.0 * w`).
fn equilibrate_weights_pow2(weights: &Weights) -> Weights {
    let equilibrate_slice = |w: &[f64]| -> Vec<f64> {
        let w_max = inf_norm(w);
        if !w_max.is_finite() || w_max <= 0.0 {
            return w.to_vec();
        }
        let s = exact_pow2_scale(w_max);
        if !s.is_finite() || s <= 0.0 {
            return w.to_vec();
        }
        let mut out = Vec::with_capacity(w.len());
        for &wi in w {
            if wi == 0.0 {
                out.push(0.0);
            } else {
                let scaled = wi / s;
                if !scaled.is_finite() || scaled <= 0.0 {
                    return w.to_vec();
                }
                out.push(scaled);
            }
        }
        out
    };
    match weights {
        Weights::Uniform => Weights::Uniform,
        Weights::Frequency(w) => Weights::Frequency(w.clone()),
        Weights::Analytic(w) => Weights::Analytic(equilibrate_slice(w)),
        Weights::Sampling(w) => Weights::Sampling(equilibrate_slice(w)),
    }
}

/// Validated, active-sample permutation plan built once prior to the Monte Carlo loop.
enum CompiledPermPlan {
    Unrestricted,
    WithinStrata {
        /// Active row indices per stratum, sorted deterministically by stratum label.
        strata_rows: Vec<Vec<usize>>,
    },
    Cluster {
        /// Active row indices per compact cluster `0..G_perm`.
        cluster_rows: Vec<Vec<usize>>,
        /// Constant treatment value per compact cluster `0..G_perm`.
        cluster_d: Vec<f64>,
    },
    WithinStrataAndCluster {
        /// Active row indices per compact cluster `0..G_perm`.
        cluster_rows: Vec<Vec<usize>>,
        /// Constant treatment value per compact cluster `0..G_perm`.
        cluster_d: Vec<f64>,
        /// Compact cluster indices belonging to each stratum (sorted by stratum label).
        stratum_clusters: Vec<Vec<usize>>,
    },
}

impl CompiledPermPlan {
    fn compile(
        scheme: &RiPermutationScheme,
        active_indices: &[usize],
        d_act: &[f64],
    ) -> SoResult<Self> {
        let n_act = d_act.len();
        if n_act < 2 {
            return Err(SoError::InsufficientObservations {
                context: "ritest active sample".to_owned(),
                required: 2,
                actual: n_act,
            });
        }

        let mut global_lo = f64::INFINITY;
        let mut global_hi = f64::NEG_INFINITY;
        for &v in d_act {
            global_lo = global_lo.min(v);
            global_hi = global_hi.max(v);
        }
        let global_span = global_hi - global_lo;
        // Shift-invariant within-cluster constancy tolerance (robust under +1e13 constant shifts).
        let cluster_const_tol = 4.0 * f64::EPSILON * global_span;

        match scheme {
            RiPermutationScheme::Unrestricted => {
                if !global_span.is_finite() || global_span <= 0.0 {
                    return Err(SoError::InvalidInput(
                        "ritest: Unrestricted target regressor has zero variation across active \
                         observations"
                            .to_owned(),
                    ));
                }
                Ok(Self::Unrestricted)
            }
            RiPermutationScheme::WithinStrata { strata } => {
                let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (act_pos, &orig_idx) in active_indices.iter().enumerate() {
                    groups.entry(strata[orig_idx]).or_default().push(act_pos);
                }
                let strata_rows: Vec<Vec<usize>> = groups.into_values().collect();
                let mut has_variation = false;
                for rows in &strata_rows {
                    if rows.len() < 2 {
                        continue;
                    }
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for &r in rows {
                        let v = d_act[r];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    if hi > lo {
                        has_variation = true;
                        break;
                    }
                }
                if !has_variation {
                    return Err(SoError::InvalidInput(
                        "ritest: WithinStrata target regressor has zero within-stratum variation \
                         across all active strata"
                            .to_owned(),
                    ));
                }
                Ok(Self::WithinStrata { strata_rows })
            }
            RiPermutationScheme::Cluster { clusters } => {
                let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (act_pos, &orig_idx) in active_indices.iter().enumerate() {
                    groups.entry(clusters[orig_idx]).or_default().push(act_pos);
                }
                if groups.len() < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "ritest: Cluster permutation requires at least 2 active clusters, got {}",
                        groups.len()
                    )));
                }
                let mut cluster_rows = Vec::with_capacity(groups.len());
                let mut cluster_d = Vec::with_capacity(groups.len());
                let mut cl_lo = f64::INFINITY;
                let mut cl_hi = f64::NEG_INFINITY;
                for (cl_id, rows) in groups {
                    let d0 = d_act[rows[0]];
                    for &r in &rows {
                        if (d_act[r] - d0).abs() > cluster_const_tol {
                            return Err(SoError::InvalidInput(format!(
                                "ritest: Cluster permutation requires target regressor to be \
                                 constant within every active cluster (cluster {cl_id} varies)"
                            )));
                        }
                    }
                    cl_lo = cl_lo.min(d0);
                    cl_hi = cl_hi.max(d0);
                    cluster_rows.push(rows);
                    cluster_d.push(d0);
                }
                if !cl_hi.is_finite() || !cl_lo.is_finite() || cl_hi <= cl_lo {
                    return Err(SoError::InvalidInput(
                        "ritest: Cluster target regressor has zero variation across active clusters"
                            .to_owned(),
                    ));
                }
                Ok(Self::Cluster {
                    cluster_rows,
                    cluster_d,
                })
            }
            RiPermutationScheme::WithinStrataAndCluster { strata, clusters } => {
                let mut cl_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (act_pos, &orig_idx) in active_indices.iter().enumerate() {
                    cl_groups
                        .entry(clusters[orig_idx])
                        .or_default()
                        .push(act_pos);
                }
                if cl_groups.len() < 2 {
                    return Err(SoError::InvalidInput(format!(
                        "ritest: WithinStrataAndCluster permutation requires at least 2 active \
                         clusters, got {}",
                        cl_groups.len()
                    )));
                }

                let mut cluster_rows = Vec::with_capacity(cl_groups.len());
                let mut cluster_d = Vec::with_capacity(cl_groups.len());
                let mut strata_to_clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

                for (cl_id, rows) in cl_groups {
                    let s0 = strata[active_indices[rows[0]]];
                    let d0 = d_act[rows[0]];
                    for &r in &rows {
                        if strata[active_indices[r]] != s0 {
                            return Err(SoError::InvalidInput(format!(
                                "ritest: WithinStrataAndCluster requires every active cluster to \
                                 lie strictly inside a single stratum (cluster {cl_id} crosses strata)"
                            )));
                        }
                        if (d_act[r] - d0).abs() > cluster_const_tol {
                            return Err(SoError::InvalidInput(format!(
                                "ritest: WithinStrataAndCluster requires target regressor to be \
                                 constant within every active cluster (cluster {cl_id} varies)"
                            )));
                        }
                    }
                    let compact_cl = cluster_rows.len();
                    cluster_rows.push(rows);
                    cluster_d.push(d0);
                    strata_to_clusters.entry(s0).or_default().push(compact_cl);
                }

                let stratum_clusters: Vec<Vec<usize>> = strata_to_clusters.into_values().collect();
                let mut has_variation = false;
                for cl_ids in &stratum_clusters {
                    if cl_ids.len() < 2 {
                        continue;
                    }
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for &cid in cl_ids {
                        let v = cluster_d[cid];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    if hi > lo {
                        has_variation = true;
                        break;
                    }
                }
                if !has_variation {
                    return Err(SoError::InvalidInput(
                        "ritest: WithinStrataAndCluster target regressor has zero within-stratum \
                         variation across all active strata"
                            .to_owned(),
                    ));
                }

                Ok(Self::WithinStrataAndCluster {
                    cluster_rows,
                    cluster_d,
                    stratum_clusters,
                })
            }
        }
    }

    /// Generate a deterministic permuted active-sample treatment vector into `out` from
    /// `base_d` (either raw active `d_act` or pre-demeaned `d_tilde` on the 0-pass fast path).
    fn permute_into(
        &self,
        base_d: &[f64],
        rng: &mut SoRng,
        out: &mut [f64],
        scratch_vals: &mut Vec<f64>,
    ) {
        match self {
            Self::Unrestricted => {
                out.copy_from_slice(base_d);
                rng.shuffle(out);
            }
            Self::WithinStrata { strata_rows } => {
                for rows in strata_rows {
                    if rows.len() <= 1 {
                        if let Some(&r) = rows.first() {
                            out[r] = base_d[r];
                        }
                        continue;
                    }
                    scratch_vals.clear();
                    for &r in rows {
                        scratch_vals.push(base_d[r]);
                    }
                    rng.shuffle(scratch_vals);
                    for (&r, &v) in rows.iter().zip(scratch_vals.iter()) {
                        out[r] = v;
                    }
                }
            }
            Self::Cluster {
                cluster_rows,
                cluster_d,
            } => {
                scratch_vals.clear();
                scratch_vals.extend_from_slice(cluster_d);
                rng.shuffle(scratch_vals);
                for (rows, &val) in cluster_rows.iter().zip(scratch_vals.iter()) {
                    for &r in rows {
                        out[r] = val;
                    }
                }
            }
            Self::WithinStrataAndCluster {
                cluster_rows,
                cluster_d,
                stratum_clusters,
            } => {
                for cl_ids in stratum_clusters {
                    if cl_ids.len() <= 1 {
                        if let Some(&cid) = cl_ids.first() {
                            let val = cluster_d[cid];
                            for &r in &cluster_rows[cid] {
                                out[r] = val;
                            }
                        }
                        continue;
                    }
                    scratch_vals.clear();
                    for &cid in cl_ids {
                        scratch_vals.push(cluster_d[cid]);
                    }
                    rng.shuffle(scratch_vals);
                    for (&cid, &val) in cl_ids.iter().zip(scratch_vals.iter()) {
                        for &r in &cluster_rows[cid] {
                            out[r] = val;
                        }
                    }
                }
            }
        }
    }

    /// Return `true` iff every active stratum maps to a single compact `fe_0` group ID
    /// (enabling the 0-HDFE-pass fast path when `weights == Uniform` and `n_fe_dims == 1`).
    fn is_within_strata_nested_in_fe0(&self, compact_fe0: &[u32]) -> bool {
        let Self::WithinStrata { strata_rows } = self else {
            return false;
        };
        for rows in strata_rows {
            if let Some(&first) = rows.first() {
                let g0 = compact_fe0[first];
                if rows.iter().any(|&r| compact_fe0[r] != g0) {
                    return false;
                }
            }
        }
        true
    }
}

/// Precomputed control-space factors for exact $O(p^2)$ partitioned bread updates under
/// `MultiWayCluster { clip_psd: true }` when $p \ge 2$.
struct MultiWayPsdState {
    /// Inverse of the column-equilibrated upper-triangular factor $R_{\text{eq}}^{-1}$ ($r_{-d} \times r_{-d}$).
    r_eq_inv: Mat<f64>,
    /// Pre-demeaned power-of-two column scales of the $r_{-d}$ independent controls.
    indep_scales: Vec<f64>,
    /// Original-unit control bread $B_{-d} = (A_{\text{indep}}^\top A_{\text{indep}})^{-1}$ ($r_{-d} \times r_{-d}$).
    b_minus_d: Mat<f64>,
    /// Original-unit whitened independent controls $A_{\text{indep}}$ (`r_{-d}` columns of length `n_act`).
    indep_ctrl_w: Vec<Vec<f64>>,
}

/// Precompiled variance evaluator for studentized randomization-$t$ draws.
enum Compiled1DVcov {
    Homoskedastic {
        inv_sqrt_df_resid: f64,
    },
    HC0,
    HC1 {
        sqrt_n_over_df: f64,
    },
    HC2 {
        hat_minus_d: Option<Vec<f64>>,
    },
    HC3 {
        hat_minus_d: Option<Vec<f64>>,
    },
    HC4 {
        hat_minus_d: Option<Vec<f64>>,
        n_over_r_full: f64,
    },
    OneWayCluster {
        codes: Vec<u32>,
        n_clusters: usize,
        sqrt_ssc: f64,
    },
    MultiWayCluster {
        /// `(compact_codes, n_groups, signed_ssc_factor)` per non-empty inclusion-exclusion subset.
        subsets: Vec<(Vec<u32>, usize, f64)>,
        clip_psd: bool,
        max_groups: usize,
        /// Present when `clip_psd && clusters.len() >= 2 && r_minus_d >= 1` for exact $p \times p$
        /// eigenvalue PSD projection matching `FeOlsModel` / `so_reg::compute_sandwich_vcov`.
        psd_state: Option<Box<MultiWayPsdState>>,
    },
    Hac {
        kernel: HacKernel,
        lags: Option<usize>,
        /// Original-unit whitened control columns (`p - 1` columns) retained only when
        /// `lags.is_none() && p >= 2` to compute the exact pooled $p$-column Andrews bandwidth.
        ctrl_w_pooled: Option<Vec<Vec<f64>>>,
    },
    DriscollKraay {
        time_codes: Vec<u32>,
        n_periods: usize,
        lags: Option<usize>,
        /// Original-unit whitened control columns (`p - 1` columns) retained only when
        /// `lags.is_none() && p >= 2` to compute the exact pooled $p$-column Andrews bandwidth.
        ctrl_w_pooled: Option<Vec<Vec<f64>>>,
    },
}

/// Check in $O(n_{\text{act}})$ whether compact `0..k_g` FE IDs are strictly nested inside `cluster`.
fn is_compact_fe_nested_in_cluster(fe_compact: &[u32], k_g: usize, cluster: &[usize]) -> bool {
    if fe_compact.len() != cluster.len() || fe_compact.is_empty() {
        return false;
    }
    let mut mapped: Vec<Option<usize>> = vec![None; k_g];
    for (&f, &c) in fe_compact.iter().zip(cluster.iter()) {
        let slot = &mut mapped[f as usize];
        match *slot {
            Some(prev) if prev != c => return false,
            Some(_) => {}
            None => *slot = Some(c),
        }
    }
    true
}

/// Compute covariance `df_resid` matching `FeOlsModel`'s `nested_fe_dof_adjust` rule.
fn compute_vcov_df_resid(
    n_act: usize,
    rank_full: usize,
    hdfe: Option<&HdfeResult>,
    active_vcov: &PanelVcovSpec,
    nested_fe_dof_adjust: bool,
) -> SoResult<f64> {
    let absorbed_dof = hdfe.map_or(0, |h| h.absorbed_dof);
    let base_df = (n_act as f64) - (rank_full as f64) - (absorbed_dof as f64);
    let Some(h) = hdfe else {
        return Ok(base_df);
    };
    if !nested_fe_dof_adjust {
        return Ok(base_df);
    }
    let cluster_slices = active_vcov.cluster_slices();
    if cluster_slices.is_empty() {
        return Ok(base_df);
    }
    let mut non_nested_intercept_dims = Vec::new();
    for dim in 0..h.n_fe_dims {
        if !h.dim_has_intercept(dim) {
            continue;
        }
        let Some(fe_compact) = h.compact_group_ids(dim) else {
            continue;
        };
        let k_g = h.group_counts[dim];
        let nested = cluster_slices
            .iter()
            .any(|cl| is_compact_fe_nested_in_cluster(fe_compact, k_g, cl));
        if !nested {
            non_nested_intercept_dims.push(dim);
        }
    }
    let eff_fe_dof = h.non_nested_absorbed_dof(&non_nested_intercept_dims)?;
    Ok(((n_act as f64) - (rank_full as f64) - (eff_fe_dof as f64)).max(1.0))
}

/// Single-column AR(1) plug-in statistics `(rho, sig_mantissa, total_exp)` matching
/// `so_reg::vcov::andrews_ar1_bandwidth`.
fn ar1_col_stats(col: &[f64]) -> Option<(f64, f64, i32)> {
    let n = col.len();
    if n <= 2 {
        return None;
    }
    let max_abs = inf_norm(col);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let col_exp = pow2_exponent(max_abs);
    let mut s_xy = 0.0_f64;
    let mut s_xx = 0.0_f64;
    for t in 1..n {
        let prev = scale_by_pow2_exp(col[t - 1], -col_exp);
        let curr = scale_by_pow2_exp(col[t], -col_exp);
        s_xy += prev * curr;
        s_xx += prev * prev;
    }
    if s_xx <= 0.0 || !s_xx.is_finite() || !s_xy.is_finite() {
        return None;
    }
    let rho = (s_xy / s_xx).clamp(-0.97, 0.97);
    let mut rss_norm = 0.0_f64;
    for t in 1..n {
        let prev = scale_by_pow2_exp(col[t - 1], -col_exp);
        let curr = scale_by_pow2_exp(col[t], -col_exp);
        let err = curr - rho * prev;
        rss_norm += err * err;
    }
    let sigma2_norm = rss_norm / ((n - 1) as f64);
    if sigma2_norm <= 0.0 || !sigma2_norm.is_finite() {
        return None;
    }
    let sig = sigma2_norm.sqrt();
    let sig_e_rel = pow2_exponent(sig);
    let sig_m = scale_by_pow2_exp(sig, -sig_e_rel);
    Some((rho, sig_m, col_exp + sig_e_rel))
}

/// Combine per-column AR(1) stats into the exact scale-equivariant Andrews (1991) automatic
/// bandwidth matching `so_reg::vcov::andrews_ar1_bandwidth`.
fn combine_andrews_ar1_stats(col_stats: &[(f64, f64, i32)], n: usize, kernel: HacKernel) -> f64 {
    if col_stats.is_empty() || n <= 2 {
        return 0.0;
    }
    let max_sigma_exp = col_stats
        .iter()
        .map(|&(_, _, e)| e)
        .fold(i32::MIN, i32::max);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for &(rho, sig_m, total_exp) in col_stats {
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

/// Evaluate pooled $p$-column Andrews (1991) automatic bandwidth over `ctrl_w` + `z_raw`
/// multiplied by `u_w`, optionally aggregated by `time_codes` for Driscoll–Kraay.
fn pooled_andrews_bandwidth(
    ctrl_w: &[Vec<f64>],
    z_raw: &[f64],
    u_w: &[f64],
    time_agg: Option<(&[u32], usize)>,
    kernel: HacKernel,
    col_buf: &mut Vec<f64>,
) -> f64 {
    let n_series = time_agg.map_or(u_w.len(), |(_, t)| t);
    if n_series <= 2 {
        return 0.0;
    }
    let mut stats = Vec::with_capacity(ctrl_w.len() + 1);
    let mut push_col = |x_w: &[f64]| {
        col_buf.clear();
        if let Some((codes, n_periods)) = time_agg {
            col_buf.resize(n_periods, 0.0);
            for ((&tc, &xw), &u) in codes.iter().zip(x_w.iter()).zip(u_w.iter()) {
                col_buf[tc as usize] += xw * u;
            }
        } else {
            col_buf.reserve(u_w.len());
            for (&xw, &u) in x_w.iter().zip(u_w.iter()) {
                col_buf.push(xw * u);
            }
        }
        if let Some(st) = ar1_col_stats(col_buf) {
            stats.push(st);
        }
    };
    for col in ctrl_w {
        push_col(col);
    }
    push_col(z_raw);
    combine_andrews_ar1_stats(&stats, n_series, kernel)
}

/// Evaluate overflow-safe 1D HAC standard deviation $\sqrt{M_{1\text{D}}}$ on `scores`,
/// using an explicit bandwidth `pooled_bw` when provided (from pooled $p$-column Andrews AR(1)).
fn compute_1d_hac_sqrt_meat(
    scores: &[f64],
    kernel: HacKernel,
    lags: Option<usize>,
    pooled_bw: Option<f64>,
    scaled_buf: &mut Vec<f64>,
) -> Option<f64> {
    let n = scores.len();
    if n == 0 {
        return None;
    }
    let max_abs = inf_norm(scores);
    if !max_abs.is_finite() || max_abs == 0.0 {
        return None;
    }
    let s = exact_pow2_scale(max_abs);
    scaled_buf.clear();
    scaled_buf.reserve(n);
    for &v in scores {
        scaled_buf.push(v / s);
    }

    let gamma0 = dot(scaled_buf, scaled_buf).ok()?;
    let (bw, max_lag) = match lags {
        Some(0) => {
            return (gamma0 > 0.0 && gamma0.is_finite()).then(|| gamma0.sqrt() * s);
        }
        Some(l) => {
            let l_eff = l.min(n.saturating_sub(1));
            match kernel {
                HacKernel::QuadraticSpectral => (l_eff as f64, n.saturating_sub(1)),
                HacKernel::Bartlett | HacKernel::Parzen => ((l_eff + 1) as f64, l_eff),
            }
        }
        None => {
            let b = match pooled_bw {
                Some(bw_p) => bw_p,
                None => ar1_col_stats(scaled_buf)
                    .map_or(0.0, |st| combine_andrews_ar1_stats(&[st], n, kernel)),
            };
            if b <= 0.0 {
                return (gamma0 > 0.0 && gamma0.is_finite()).then(|| gamma0.sqrt() * s);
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

    let mut meat_scaled = gamma0;
    for lag in 1..=max_lag {
        let w = hac_kernel_weight(kernel, (lag as f64) / bw);
        if w == 0.0 {
            continue;
        }
        let len = n - lag;
        let g_l = dot(&scaled_buf[lag..], &scaled_buf[..len]).ok()?;
        meat_scaled += 2.0 * w * g_l;
    }
    if !meat_scaled.is_finite() || meat_scaled <= 0.0 {
        return None;
    }
    let out = meat_scaled.sqrt() * s;
    (out.is_finite() && out > 0.0).then_some(out)
}

impl Compiled1DVcov {
    #[allow(
        clippy::too_many_arguments,
        reason = "internal VCOV compiler bundling precomputed design factors for S1/S2 parity"
    )]
    fn compile(
        active_vcov: &PanelVcovSpec,
        n_act: usize,
        rank_full: usize,
        df_resid: f64,
        df_resid_vcov: f64,
        hat_minus_d: Option<Vec<f64>>,
        psd_state: Option<Box<MultiWayPsdState>>,
        ctrl_w_pooled: Option<Vec<Vec<f64>>>,
    ) -> SoResult<Self> {
        match active_vcov {
            PanelVcovSpec::Homoskedastic => Ok(Self::Homoskedastic {
                inv_sqrt_df_resid: 1.0 / df_resid.sqrt(),
            }),
            PanelVcovSpec::HC0 => Ok(Self::HC0),
            PanelVcovSpec::HC1 => Ok(Self::HC1 {
                sqrt_n_over_df: ((n_act as f64) / df_resid).sqrt(),
            }),
            PanelVcovSpec::HC2 => Ok(Self::HC2 { hat_minus_d }),
            PanelVcovSpec::HC3 => Ok(Self::HC3 { hat_minus_d }),
            PanelVcovSpec::HC4 => Ok(Self::HC4 {
                hat_minus_d,
                n_over_r_full: (n_act as f64) / (rank_full.max(1) as f64),
            }),
            PanelVcovSpec::OneWayCluster {
                clusters,
                small_sample_correction,
            } => {
                let mut map: BTreeMap<usize, u32> = BTreeMap::new();
                let mut codes = Vec::with_capacity(n_act);
                for &cl in clusters {
                    let next = u32::try_from(map.len()).map_err(|_| {
                        SoError::InvalidInput("cluster count exceeds u32::MAX".to_owned())
                    })?;
                    let code = *map.entry(cl).or_insert(next);
                    codes.push(code);
                }
                let g = map.len();
                if g < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "cluster-robust covariance requires at least 2 clusters"
                            .to_owned(),
                        required: 2,
                        actual: g,
                    });
                }
                let ssc = if *small_sample_correction {
                    let gf = g as f64;
                    (gf / (gf - 1.0)) * (((n_act as f64) - 1.0) / df_resid_vcov)
                } else {
                    1.0
                };
                Ok(Self::OneWayCluster {
                    codes,
                    n_clusters: g,
                    sqrt_ssc: ssc.sqrt(),
                })
            }
            PanelVcovSpec::MultiWayCluster {
                clusters,
                small_sample_correction,
                clip_psd,
            } => {
                let d = clusters.len();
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
                let n_subsets = (1usize << d) - 1;
                let mut subsets = Vec::with_capacity(n_subsets);
                let mut max_groups = 0usize;
                for mask in 1..=n_subsets {
                    let k_bits = mask.count_ones() as usize;
                    let sign = if (k_bits - 1).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    };
                    let mut key_to_code: BTreeMap<Vec<usize>, u32> = BTreeMap::new();
                    let mut codes = Vec::with_capacity(n_act);
                    for i in 0..n_act {
                        let mut key = Vec::with_capacity(k_bits);
                        for (bit, way) in clusters.iter().enumerate() {
                            if (mask & (1usize << bit)) != 0 {
                                key.push(way[i]);
                            }
                        }
                        let next = u32::try_from(key_to_code.len()).map_err(|_| {
                            SoError::InvalidInput("cluster count exceeds u32::MAX".to_owned())
                        })?;
                        let code = *key_to_code.entry(key).or_insert(next);
                        codes.push(code);
                    }
                    let g_count = key_to_code.len();
                    if g_count < 2 {
                        return Err(SoError::InsufficientObservations {
                            context: "multi-way cluster intersection requires at least 2 clusters"
                                .to_owned(),
                            required: 2,
                            actual: g_count,
                        });
                    }
                    let ssc = if *small_sample_correction {
                        let gf = g_count as f64;
                        (gf / (gf - 1.0)) * (((n_act as f64) - 1.0) / df_resid_vcov)
                    } else {
                        1.0
                    };
                    max_groups = max_groups.max(g_count);
                    subsets.push((codes, g_count, sign * ssc));
                }
                let do_clip_psd = *clip_psd && d >= 2;
                Ok(Self::MultiWayCluster {
                    subsets,
                    clip_psd: do_clip_psd,
                    max_groups,
                    psd_state: if do_clip_psd { psd_state } else { None },
                })
            }
            PanelVcovSpec::Hac { kernel, lags } => Ok(Self::Hac {
                kernel: *kernel,
                lags: *lags,
                ctrl_w_pooled: if lags.is_none() { ctrl_w_pooled } else { None },
            }),
            PanelVcovSpec::DriscollKraay { time_ids, lags } => {
                // Sort unique time IDs via BTreeMap to match `group_sum_rows` ordering.
                let mut unique_times: Vec<usize> = time_ids.clone();
                unique_times.sort_unstable();
                unique_times.dedup();
                let t_count = unique_times.len();
                if t_count < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: "Driscoll-Kraay covariance requires at least 2 time periods"
                            .to_owned(),
                        required: 2,
                        actual: t_count,
                    });
                }
                let mut time_to_code: BTreeMap<usize, u32> = BTreeMap::new();
                for (idx, &t) in unique_times.iter().enumerate() {
                    let code = u32::try_from(idx).map_err(|_| {
                        SoError::InvalidInput("time period count exceeds u32::MAX".to_owned())
                    })?;
                    time_to_code.insert(t, code);
                }
                let time_codes: Vec<u32> = time_ids.iter().map(|t| time_to_code[t]).collect();
                Ok(Self::DriscollKraay {
                    time_codes,
                    n_periods: t_count,
                    lags: *lags,
                    ctrl_w_pooled: if lags.is_none() { ctrl_w_pooled } else { None },
                })
            }
        }
    }

    fn group_buf_len(&self) -> usize {
        match self {
            Self::OneWayCluster { n_clusters, .. } => *n_clusters,
            Self::MultiWayCluster { max_groups, .. } => *max_groups,
            Self::DriscollKraay { n_periods, .. } => *n_periods,
            _ => 0,
        }
    }

    fn needs_z_raw(&self) -> bool {
        matches!(
            self,
            Self::MultiWayCluster {
                psd_state: Some(_),
                ..
            } | Self::Hac {
                ctrl_w_pooled: Some(_),
                ..
            } | Self::DriscollKraay {
                ctrl_w_pooled: Some(_),
                ..
            }
        )
    }

    /// Evaluate the unscaled 1D standard error denominator `se_scaled * e_d_norm` so that
    /// `t_stat = (e_d_unit^T e_y_w_scaled) / se_numer` is strictly scale-invariant and overflow-safe.
    ///
    /// Returns `None` if the variance estimate is zero, negative (non-PSD), non-finite, or
    /// hits leverage boundary `1 - h_ii <= 1e-12` under `HC2`/`HC3`/`HC4`.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot-path zero-allocation evaluator passing reusable per-worker scratch buffers"
    )]
    fn eval_se_numer(
        &self,
        e_d_unit: &[f64],
        e_d_norm: f64,
        c_total: &[f64],
        z_raw: &[f64],
        u_w: &[f64],
        score_buf: &mut [f64],
        group_buf: &mut [f64],
        hac_buf: &mut Vec<f64>,
        gamma_buf: &mut [f64],
    ) -> Option<f64> {
        match self {
            Self::Homoskedastic { inv_sqrt_df_resid } => {
                let se_num = l2_norm(u_w) * (*inv_sqrt_df_resid);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::HC0 => {
                for ((dst, &ed), &u) in score_buf.iter_mut().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    *dst = ed * u;
                }
                let se_num = l2_norm(score_buf);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::HC1 { sqrt_n_over_df } => {
                for ((dst, &ed), &u) in score_buf.iter_mut().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    *dst = ed * u;
                }
                let se_num = l2_norm(score_buf) * (*sqrt_n_over_df);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::HC2 { hat_minus_d } => {
                for (i, ((dst, &ed), &u)) in score_buf
                    .iter_mut()
                    .zip(e_d_unit.iter())
                    .zip(u_w.iter())
                    .enumerate()
                {
                    let h_base = hat_minus_d.as_ref().map_or(0.0, |h| h[i]);
                    let hi = h_base + ed * ed;
                    let om_h = 1.0 - hi;
                    if !om_h.is_finite() || om_h <= 1e-12 {
                        return None;
                    }
                    *dst = (ed * u) * om_h.powf(-0.5);
                }
                let se_num = l2_norm(score_buf);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::HC3 { hat_minus_d } => {
                for (i, ((dst, &ed), &u)) in score_buf
                    .iter_mut()
                    .zip(e_d_unit.iter())
                    .zip(u_w.iter())
                    .enumerate()
                {
                    let h_base = hat_minus_d.as_ref().map_or(0.0, |h| h[i]);
                    let hi = h_base + ed * ed;
                    let om_h = 1.0 - hi;
                    if !om_h.is_finite() || om_h <= 1e-12 {
                        return None;
                    }
                    *dst = (ed * u) / om_h;
                }
                let se_num = l2_norm(score_buf);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::HC4 {
                hat_minus_d,
                n_over_r_full,
            } => {
                for (i, ((dst, &ed), &u)) in score_buf
                    .iter_mut()
                    .zip(e_d_unit.iter())
                    .zip(u_w.iter())
                    .enumerate()
                {
                    let h_base = hat_minus_d.as_ref().map_or(0.0, |h| h[i]);
                    let hi = h_base + ed * ed;
                    let om_h = 1.0 - hi;
                    if !om_h.is_finite() || om_h <= 1e-12 {
                        return None;
                    }
                    let delta = (hi * (*n_over_r_full)).min(4.0);
                    *dst = (ed * u) * om_h.powf(-0.5 * delta);
                }
                let se_num = l2_norm(score_buf);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::OneWayCluster {
                codes,
                n_clusters,
                sqrt_ssc,
            } => {
                let sums = &mut group_buf[..*n_clusters];
                sums.fill(0.0);
                for ((&c, &ed), &u) in codes.iter().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    sums[c as usize] += ed * u;
                }
                let se_num = l2_norm(sums) * (*sqrt_ssc);
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::MultiWayCluster {
                subsets,
                clip_psd,
                psd_state,
                ..
            } => {
                if let Some(psd) = psd_state {
                    // Exact O(r^2) partitioned bread + r x r multi-way meat + SymEig nearest_psd(0.0)
                    // matching FeOlsModel / so_reg::compute_sandwich_vcov to 15 digits.
                    let r_c = psd.indep_scales.len();
                    let r = r_c + 1;
                    let gamma = &mut gamma_buf[..r_c];
                    mat_vec_mul_into(psd.r_eq_inv.as_ref(), c_total, gamma).ok()?;
                    for (g_slot, &s_k) in gamma.iter_mut().zip(psd.indep_scales.iter()) {
                        *g_slot /= s_k;
                    }
                    let tau_b = e_d_norm * e_d_norm;
                    if !tau_b.is_finite() || tau_b <= 0.0 {
                        return None;
                    }
                    let inv_tau = 1.0 / tau_b;
                    if !inv_tau.is_finite() {
                        return None;
                    }

                    let mut bread = Mat::<f64>::zeros(r, r);
                    for i in 0..r_c {
                        for j in 0..r_c {
                            bread[(i, j)] = psd.b_minus_d[(i, j)] + inv_tau * gamma[i] * gamma[j];
                        }
                        let off = -inv_tau * gamma[i];
                        bread[(i, r_c)] = off;
                        bread[(r_c, i)] = off;
                    }
                    bread[(r_c, r_c)] = inv_tau;

                    let mut total_meat = Mat::<f64>::zeros(r, r);
                    for (codes, n_grp, factor) in subsets {
                        let mut grp_sums = Mat::<f64>::zeros(*n_grp, r);
                        for (row_i, &code) in codes.iter().enumerate() {
                            let g = code as usize;
                            let ui = u_w[row_i];
                            for k in 0..r_c {
                                grp_sums[(g, k)] += ui * psd.indep_ctrl_w[k][row_i];
                            }
                            grp_sums[(g, r_c)] += ui * z_raw[row_i];
                        }
                        let sub_meat = safe_gram_xtx(grp_sums.as_ref()).ok()?;
                        mat_axpy_in_place(*factor, sub_meat.as_ref(), total_meat.as_mut()).ok()?;
                    }
                    symmetrize(&mut total_meat).ok()?;

                    let bm = mat_mul(bread.as_ref(), total_meat.as_ref()).ok()?;
                    let mut vcov = mat_mul_t(bm.as_ref(), bread.as_ref()).ok()?;
                    symmetrize(&mut vcov).ok()?;
                    let vcov_psd = SymEigSolver::factor(vcov.as_ref())
                        .ok()?
                        .nearest_psd(0.0)
                        .ok()?;
                    let v_dd = vcov_psd[(r_c, r_c)];
                    if !v_dd.is_finite() || v_dd <= 0.0 {
                        return None;
                    }
                    let se_num = v_dd.sqrt() * e_d_norm;
                    return (se_num.is_finite() && se_num > 0.0).then_some(se_num);
                }

                for ((dst, &ed), &u) in score_buf.iter_mut().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    *dst = ed * u;
                }
                let max_abs = inf_norm(score_buf);
                if !max_abs.is_finite() || max_abs == 0.0 {
                    return None;
                }
                let scale = exact_pow2_scale(max_abs);
                let mut total_scaled = 0.0_f64;
                for (codes, n_grp, factor) in subsets {
                    let sums = &mut group_buf[..*n_grp];
                    sums.fill(0.0);
                    for (&c, &si) in codes.iter().zip(score_buf.iter()) {
                        sums[c as usize] += si / scale;
                    }
                    let nrm = l2_norm(sums);
                    total_scaled += (*factor) * (nrm * nrm);
                }
                if *clip_psd && total_scaled < 0.0 {
                    total_scaled = 0.0;
                }
                if !total_scaled.is_finite() || total_scaled <= 0.0 {
                    return None;
                }
                let se_num = total_scaled.sqrt() * scale;
                (se_num.is_finite() && se_num > 0.0).then_some(se_num)
            }
            Self::Hac {
                kernel,
                lags,
                ctrl_w_pooled,
            } => {
                let pooled_bw = ctrl_w_pooled
                    .as_ref()
                    .map(|cw| pooled_andrews_bandwidth(cw, z_raw, u_w, None, *kernel, hac_buf));
                for ((dst, &ed), &u) in score_buf.iter_mut().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    *dst = ed * u;
                }
                compute_1d_hac_sqrt_meat(score_buf, *kernel, *lags, pooled_bw, hac_buf)
            }
            Self::DriscollKraay {
                time_codes,
                n_periods,
                lags,
                ctrl_w_pooled,
            } => {
                let pooled_bw = ctrl_w_pooled.as_ref().map(|cw| {
                    pooled_andrews_bandwidth(
                        cw,
                        z_raw,
                        u_w,
                        Some((time_codes.as_slice(), *n_periods)),
                        HacKernel::Bartlett,
                        hac_buf,
                    )
                });
                let sums = &mut group_buf[..*n_periods];
                sums.fill(0.0);
                for ((&tc, &ed), &u) in time_codes.iter().zip(e_d_unit.iter()).zip(u_w.iter()) {
                    sums[tc as usize] += ed * u;
                }
                compute_1d_hac_sqrt_meat(sums, HacKernel::Bartlett, *lags, pooled_bw, hac_buf)
            }
        }
    }
}

/// Reusable per-worker scratch buffers for zero-allocation permutation evaluation.
struct DrawScratch {
    d_buf: Vec<f64>,
    z_raw_buf: Vec<f64>,
    c_buf: Vec<f64>,
    c2_buf: Vec<f64>,
    u_buf: Vec<f64>,
    score_buf: Vec<f64>,
    group_buf: Vec<f64>,
    hac_buf: Vec<f64>,
    gamma_buf: Vec<f64>,
    perm_vals: Vec<f64>,
}

impl DrawScratch {
    fn new(
        n_act: usize,
        r_minus_d: usize,
        group_len: usize,
        needs_tstat: bool,
        needs_z_raw: bool,
    ) -> Self {
        Self {
            d_buf: vec![0.0_f64; n_act],
            z_raw_buf: if needs_z_raw {
                vec![0.0_f64; n_act]
            } else {
                Vec::new()
            },
            c_buf: vec![0.0_f64; r_minus_d],
            c2_buf: vec![0.0_f64; r_minus_d],
            u_buf: if needs_tstat {
                vec![0.0_f64; n_act]
            } else {
                Vec::new()
            },
            score_buf: if needs_tstat {
                vec![0.0_f64; n_act]
            } else {
                Vec::new()
            },
            group_buf: vec![0.0_f64; group_len],
            hac_buf: Vec::new(),
            gamma_buf: vec![0.0_f64; r_minus_d],
            perm_vals: Vec::new(),
        }
    }
}

/// Shared read-only FWL projection context evaluated across every permutation draw.
struct FwlContext<'a> {
    sqrt_w: Option<&'a [f64]>,
    q_pre: Option<&'a PrevalidatedMat>,
    /// Power-of-two equilibrated whitened residualized outcome $e_y_w / y_{\text{scale}}$.
    e_y_w_scaled: &'a [f64],
    /// Exact power-of-two outcome scale restoring original units of $\hat{\beta}_d - \beta_{d,0}$.
    y_scale: f64,
    degen_norm_tol: f64,
    stat_kind: RiStatKind,
    vcov_1d: Option<&'a Compiled1DVcov>,
    needs_z_raw: bool,
}

impl FwlContext<'_> {
    /// Project `d_tilde_act` (already demeaned against FEs, unwhitened) against $Q_{-d}$ and
    /// evaluate either `Coef` ($\hat{\beta}_d^{(b)} - \beta_{d,0}$) or `TStat`
    /// ($(\hat{\beta}_d^{(b)} - \beta_{d,0}) / \widehat{\mathrm{SE}}^{(b)}$).
    ///
    /// Returns `Ok(None)` for degenerate draws (`||W^{1/2} e_d||_2 <= degen_norm_tol` or
    /// zero/non-finite studentized denominator), and propagates [`SoError::NumericalInstability`]
    /// on genuine floating-point overflow.
    fn eval_demeaned_draw(
        &self,
        d_tilde_act: &[f64],
        scratch: &mut DrawScratch,
    ) -> SoResult<Option<(f64, f64)>> {
        // Whiten into scratch.d_buf: z = W^{1/2} d_tilde.
        if let Some(sw) = self.sqrt_w {
            for ((dst, &dv), &s) in scratch
                .d_buf
                .iter_mut()
                .zip(d_tilde_act.iter())
                .zip(sw.iter())
            {
                *dst = s * dv;
            }
        } else {
            scratch.d_buf.copy_from_slice(d_tilde_act);
        }

        if self.needs_z_raw {
            scratch.z_raw_buf.copy_from_slice(&scratch.d_buf);
        }

        // Project out W-orthonormal control basis Q_{-d} with Kahan-Parlett re-orthogonalization,
        // accumulating exact total projection c_total = c_1 + c_2 into scratch.c_buf.
        if let Some(q_pre) = self.q_pre {
            let norm_before = l2_norm(&scratch.d_buf);
            if !norm_before.is_finite() || norm_before <= self.degen_norm_tol {
                return Ok(None);
            }
            q_pre.mat_vec_t_update(0.0, &mut scratch.c_buf, 1.0, &scratch.d_buf)?;
            q_pre.mat_vec_update(1.0, &mut scratch.d_buf, -1.0, &scratch.c_buf)?;
            let norm_after = l2_norm(&scratch.d_buf);
            if norm_after < 0.5 * norm_before {
                q_pre.mat_vec_t_update(0.0, &mut scratch.c2_buf, 1.0, &scratch.d_buf)?;
                q_pre.mat_vec_update(1.0, &mut scratch.d_buf, -1.0, &scratch.c2_buf)?;
                for (c1, &c2) in scratch.c_buf.iter_mut().zip(scratch.c2_buf.iter()) {
                    *c1 += c2;
                }
            }
        }

        let e_d_norm = l2_norm(&scratch.d_buf);
        if !e_d_norm.is_finite() || e_d_norm <= self.degen_norm_tol {
            return Ok(None);
        }

        // Normalize into unit vector e_d_unit = e_d_w / ||e_d_w||_2 (overflow-safe across 1e±250).
        let inv_norm = 1.0 / e_d_norm;
        if inv_norm.is_finite() {
            for v in &mut scratch.d_buf {
                *v *= inv_norm;
            }
        } else {
            for v in &mut scratch.d_buf {
                *v /= e_d_norm;
            }
        }

        // Bounded subnormal-safe inner product on equilibrated e_y_w_scaled (never swallows overflow).
        let a_scaled = so_linalg::dot_gradual(&scratch.d_buf, self.e_y_w_scaled)?;
        let delta_coef = (a_scaled / e_d_norm) * self.y_scale;
        if !delta_coef.is_finite() {
            return Err(SoError::NumericalInstability(
                "ritest: coefficient contrast overflowed finite precision".to_owned(),
            ));
        }

        match self.stat_kind {
            RiStatKind::Coef => Ok(Some((delta_coef, delta_coef))),
            RiStatKind::TStat => {
                // Scaled whitened residual u_w_scaled = e_y_w_scaled - a_scaled * e_d_unit.
                for ((u_slot, &ey), &ed) in scratch
                    .u_buf
                    .iter_mut()
                    .zip(self.e_y_w_scaled.iter())
                    .zip(scratch.d_buf.iter())
                {
                    *u_slot = ey - a_scaled * ed;
                }
                let Some(vcov_1d) = self.vcov_1d else {
                    return Ok(None);
                };
                let Some(se_numer) = vcov_1d.eval_se_numer(
                    &scratch.d_buf,
                    e_d_norm,
                    &scratch.c_buf,
                    &scratch.z_raw_buf,
                    &scratch.u_buf,
                    &mut scratch.score_buf,
                    &mut scratch.group_buf,
                    &mut scratch.hac_buf,
                    &mut scratch.gamma_buf,
                ) else {
                    return Ok(None);
                };
                let t_stat = a_scaled / se_numer;
                if !t_stat.is_finite() {
                    return Ok(None);
                }
                Ok(Some((delta_coef, t_stat)))
            }
        }
    }
}

/// Compute exact Clopper–Pearson two-sided `(1 - alpha)` binomial CI for `k` successes in `n` trials,
/// clamped to `[0.0, 1.0]`.
fn clopper_pearson_ci(k: usize, n: usize, alpha: f64) -> SoResult<(f64, f64)> {
    let half_alpha = 0.5 * alpha;
    let lo = if k == 0 {
        0.0
    } else {
        let beta_lo = Beta::new(k as f64, (n - k + 1) as f64)?;
        beta_lo.ppf(half_alpha)
    };
    let hi = if k >= n {
        1.0
    } else {
        let beta_hi = Beta::new((k + 1) as f64, (n - k) as f64)?;
        beta_hi.ppf(1.0 - half_alpha)
    };
    Ok((lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0)))
}

/// Validate permutation-scheme vector lengths against `n_raw`.
fn validate_scheme_len(scheme: &RiPermutationScheme, n_raw: usize) -> SoResult<()> {
    match scheme {
        RiPermutationScheme::Unrestricted => Ok(()),
        RiPermutationScheme::WithinStrata { strata } => {
            if strata.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "RiPermutationScheme::WithinStrata strata".to_owned(),
                    expected: n_raw,
                    actual: strata.len(),
                });
            }
            Ok(())
        }
        RiPermutationScheme::Cluster { clusters } => {
            if clusters.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "RiPermutationScheme::Cluster clusters".to_owned(),
                    expected: n_raw,
                    actual: clusters.len(),
                });
            }
            Ok(())
        }
        RiPermutationScheme::WithinStrataAndCluster { strata, clusters } => {
            if strata.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "RiPermutationScheme::WithinStrataAndCluster strata".to_owned(),
                    expected: n_raw,
                    actual: strata.len(),
                });
            }
            if clusters.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "RiPermutationScheme::WithinStrataAndCluster clusters".to_owned(),
                    expected: n_raw,
                    actual: clusters.len(),
                });
            }
            Ok(())
        }
    }
}

/// Subset a [`RiPermutationScheme`] to `kept_rows`.
fn subset_scheme(scheme: &RiPermutationScheme, kept_rows: &[usize]) -> RiPermutationScheme {
    match scheme {
        RiPermutationScheme::Unrestricted => RiPermutationScheme::Unrestricted,
        RiPermutationScheme::WithinStrata { strata } => RiPermutationScheme::WithinStrata {
            strata: kept_rows.iter().map(|&i| strata[i]).collect(),
        },
        RiPermutationScheme::Cluster { clusters } => RiPermutationScheme::Cluster {
            clusters: kept_rows.iter().map(|&i| clusters[i]).collect(),
        },
        RiPermutationScheme::WithinStrataAndCluster { strata, clusters } => {
            RiPermutationScheme::WithinStrataAndCluster {
                strata: kept_rows.iter().map(|&i| strata[i]).collect(),
                clusters: kept_rows.iter().map(|&i| clusters[i]).collect(),
            }
        }
    }
}

/// Run fast $O(B \cdot n_{\text{act}})$ Frisch–Waugh–Lovell randomization inference (`ritest`)
/// for a linear model with optional multi-way High-Dimensional Fixed Effects `fe_groups`.
///
/// Accepts both `RowMajor` and `ColMajor` [`MatRef`] design matrices `x`, typed observation
/// weights (`Uniform`, `Analytic`, or `Sampling`; refusing `Frequency`), and missing-value
/// policies (`Raise` or `Omit`; refusing `Propagate` and rejecting `±Inf` unconditionally).
///
/// # Errors
///
/// Returns [`SoError`] if:
/// - `config.n_reps < 19`, `config.null_value` is non-finite, or `config.alpha` is outside `(0, 1)`;
/// - `config.missing == MissingPolicy::Propagate` or any `±Inf` is present in `y`, `x`, or `weights`;
/// - `config.weights` is compressed [`Weights::Frequency`] ([`SoError::UnsupportedOperation`]);
/// - `config.stat_kind == RiStatKind::TStat` with `absorbed_dof > 0` and `HC2`/`HC3`/`HC4`
///   ([`SoError::UnsupportedOperation`]), or an invalid `Weights × PanelVcovSpec` combination;
/// - `Cluster` / `WithinStrataAndCluster` target regressor `d` is not constant within every active
///   cluster, or clusters cross strata in `WithinStrataAndCluster` ([`SoError::InvalidInput`]);
/// - `WithinStrata` / `WithinStrataAndCluster` target regressor `d` has zero within-stratum
///   variation across all active strata ([`SoError::InvalidInput`]);
/// - the observed target regressor is collinear with controls/FEs or all permutation draws are
///   degenerate ([`SoError::SingularMatrix`]).
pub fn ritest_feols(
    y: &[f64],
    x: MatRef<'_, f64>,
    fe_groups: &[&[usize]],
    config: &RiTestConfig,
) -> SoResult<RiTestResult> {
    config.validate_scalar_params()?;

    let n_raw = x.nrows();
    let p = x.ncols();
    if n_raw == 0 || p == 0 {
        return Err(SoError::InvalidInput(format!(
            "ritest_feols: design matrix must be non-empty, got {n_raw}x{p}"
        )));
    }
    if config.target_col >= p {
        return Err(SoError::InvalidInput(format!(
            "ritest_feols: target_col {} out of bounds for {p} regressor(s)",
            config.target_col
        )));
    }
    if y.len() != n_raw {
        return Err(SoError::DimensionMismatch {
            context: "ritest_feols response y".to_owned(),
            expected: n_raw,
            actual: y.len(),
        });
    }
    for (dim, grp) in fe_groups.iter().enumerate() {
        if grp.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: format!("ritest_feols fixed-effect dimension {dim}"),
                expected: n_raw,
                actual: grp.len(),
            });
        }
    }
    if let Some(w_raw) = config.weights.as_slice()
        && w_raw.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "ritest_feols weights".to_owned(),
            expected: n_raw,
            actual: w_raw.len(),
        });
    }
    validate_scheme_len(&config.scheme, n_raw)?;
    // Validate vcov vector lengths against n_raw before listwise omission.
    let _ = config.vcov.subset(&[], n_raw)?;

    // Extract contiguous columns (layout-agnostic for RowMajor and ColMajor) and run
    // MissingPolicy listwise omission (unconditionally rejecting ±Inf even under Omit).
    let x_cols_raw: Vec<Vec<f64>> = (0..p)
        .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
        .collect();
    let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 2);
    scan_cols.push(("y", y));
    for col in &x_cols_raw {
        scan_cols.push(("x", col.as_slice()));
    }
    if let Some(w_raw) = config.weights.as_slice() {
        scan_cols.push(("weights", w_raw));
    }
    let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
    let n_kept = kept_rows.len();

    let weights_kept = equilibrate_weights_pow2(&config.weights.select_rows(&kept_rows)?);
    let weight_kind = weights_kept.kind();
    let has_zero_weight = weights_kept.as_slice().is_some_and(|w| w.contains(&0.0));

    let y_kept: Vec<f64> = if n_kept == n_raw {
        y.to_vec()
    } else {
        kept_rows.iter().map(|&i| y[i]).collect()
    };
    let x_cols_kept: Vec<Vec<f64>> = if n_kept == n_raw {
        x_cols_raw
    } else {
        x_cols_raw
            .into_iter()
            .map(|col| kept_rows.iter().map(|&i| col[i]).collect())
            .collect()
    };
    let fe_kept_owned: Vec<Vec<usize>> = if n_kept == n_raw {
        fe_groups.iter().map(|g| g.to_vec()).collect()
    } else {
        fe_groups
            .iter()
            .map(|g| kept_rows.iter().map(|&i| g[i]).collect())
            .collect()
    };
    let fe_kept_refs: Vec<&[usize]> = fe_kept_owned.iter().map(Vec::as_slice).collect();
    let scheme_kept = if n_kept == n_raw {
        config.scheme.clone()
    } else {
        subset_scheme(&config.scheme, &kept_rows)
    };
    let vcov_kept = if n_kept == n_raw {
        config.vcov.clone()
    } else {
        config.vcov.subset(&kept_rows, n_raw)?
    };

    // Prepare HDFE or unabsorbed active sample (zero-weight and singleton pruning).
    let (hdfe_opt, active_indices): (Option<HdfeResult>, Vec<usize>) = if !fe_kept_refs.is_empty() {
        let mut spec = HdfeSpec::new(&fe_kept_refs)?
            .with_tol(config.hdfe_tol)?
            .with_max_iter(config.hdfe_max_iter)?
            .with_drop_singletons(config.drop_singletons);
        if !weights_kept.is_uniform() {
            spec = spec.with_typed_weights(&weights_kept)?;
        }
        let hdfe = spec.prepare()?;
        let act = hdfe.active_indices().to_vec();
        (Some(hdfe), act)
    } else {
        let act: Vec<usize> = match weights_kept.as_slice() {
            Some(w) => w
                .iter()
                .enumerate()
                .filter_map(|(i, &wi)| (wi > 0.0).then_some(i))
                .collect(),
            None => (0..n_kept).collect(),
        };
        if act.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "ritest_feols active sample".to_owned(),
                required: 2,
                actual: 0,
            });
        }
        (None, act)
    };

    let n_act = active_indices.len();
    let absorbed_dof = hdfe_opt.as_ref().map_or(0, |h| h.absorbed_dof);

    // Track whether any interior row of the original input was dropped (by Omit, zero-weight, or
    // singleton pruning) for strict ADR-005 HAC validation.
    let overall_orig_indices: Vec<usize> = active_indices.iter().map(|&i| kept_rows[i]).collect();
    let has_interior_omission = MissingPolicy::has_interior_omission(&overall_orig_indices);

    let active_vcov = vcov_kept.subset(&active_indices, n_kept)?;
    if config.stat_kind == RiStatKind::TStat {
        validate_panel_vcov_for_absorbed_fe(&active_vcov, absorbed_dof)?;
        validate_panel_vcov_for_weights(
            &active_vcov,
            weight_kind,
            has_interior_omission,
            has_zero_weight,
        )?;
    }

    // Active equilibrated weights (strictly positive; None for Uniform).
    let (active_weights_norm, _, _) =
        equilibrate_active_weights_for_panel(&weights_kept, &active_indices, n_kept)?;
    let sqrt_w: Option<Vec<f64>> = active_weights_norm
        .as_ref()
        .map(|w| w.iter().map(|&wi| wi.sqrt()).collect());

    // Extract active target regressor d_act and null-adjusted outcome y0 = y - beta_{d,0} * d.
    let d_kept = &x_cols_kept[config.target_col];
    let d_act: Vec<f64> = active_indices.iter().map(|&i| d_kept[i]).collect();
    let y0_kept: Vec<f64> = if config.null_value == 0.0 {
        y_kept
    } else {
        let mut out = Vec::with_capacity(n_kept);
        for (idx, (&yi, &di)) in y_kept.iter().zip(d_kept.iter()).enumerate() {
            let v = yi - config.null_value * di;
            if !v.is_finite() {
                return Err(SoError::NumericalInstability(format!(
                    "ritest_feols: null-adjusted outcome y - null_value * d overflowed at row {idx}"
                )));
            }
            out.push(v);
        }
        out
    };

    // Compile and validate permutation scheme on the active sample.
    let perm_plan = CompiledPermPlan::compile(&scheme_kept, &active_indices, &d_act)?;

    // Observed ||W^{1/2} d||_2 for degeneracy cutoff.
    let obs_d_w_norm = {
        let mut acc = L2NormAccumulator::new();
        match &sqrt_w {
            Some(sw) => {
                for (&di, &s) in d_act.iter().zip(sw.iter()) {
                    acc.add(s * di);
                }
            }
            None => {
                for &di in &d_act {
                    acc.add(di);
                }
            }
        }
        acc.finish()
    };
    if !obs_d_w_norm.is_finite() || obs_d_w_norm <= 0.0 {
        return Err(SoError::SingularMatrix(
            "ritest_feols: target regressor is identically zero on the active sample".to_owned(),
        ));
    }
    let degen_rel_tol = if hdfe_opt.as_ref().is_some_and(|h| h.n_fe_dims >= 2) {
        DEGENERATE_NORM_REL_TOL.max(10.0 * config.hdfe_tol)
    } else {
        DEGENERATE_NORM_REL_TOL
    };
    let degen_norm_tol = degen_rel_tol * obs_d_w_norm;

    // Demean [X_{-d}, d, y0] once through HDFE (or gather active rows if unabsorbed).
    let ctrl_indices: Vec<usize> = (0..p).filter(|&j| j != config.target_col).collect();
    let n_ctrl = ctrl_indices.len();

    let (ctrl_tilde, d_tilde_obs, y0_tilde): (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) =
        if let Some(ref hdfe) = hdfe_opt {
            let mut cols_to_demean: Vec<&[f64]> = Vec::with_capacity(n_ctrl + 2);
            for &j in &ctrl_indices {
                cols_to_demean.push(&x_cols_kept[j]);
            }
            cols_to_demean.push(d_kept);
            cols_to_demean.push(&y0_kept);
            let (mut demeaned, _, _) = hdfe.demean_slices(&cols_to_demean)?;
            let y0_t = demeaned.pop().ok_or_else(|| {
                SoError::NumericalInstability("HDFE demean returned missing y0 column".to_owned())
            })?;
            let d_t = demeaned.pop().ok_or_else(|| {
                SoError::NumericalInstability("HDFE demean returned missing d column".to_owned())
            })?;
            (demeaned, d_t, y0_t)
        } else {
            let ctrls = ctrl_indices
                .iter()
                .map(|&j| {
                    active_indices
                        .iter()
                        .map(|&i| x_cols_kept[j][i])
                        .collect::<Vec<f64>>()
                })
                .collect();
            let y0_a = active_indices.iter().map(|&i| y0_kept[i]).collect();
            (ctrls, d_act.clone(), y0_a)
        };

    let need_multiway_psd = config.stat_kind == RiStatKind::TStat
        && matches!(
            active_vcov,
            PanelVcovSpec::MultiWayCluster {
                ref clusters,
                clip_psd: true,
                ..
            } if clusters.len() >= 2
        );
    let need_pooled_andrews = config.stat_kind == RiStatKind::TStat
        && n_ctrl > 0
        && matches!(
            active_vcov,
            PanelVcovSpec::Hac { lags: None, .. } | PanelVcovSpec::DriscollKraay { lags: None, .. }
        );

    // Build W-orthonormal basis Q_{-d} (n_act x r_{-d}) for controls X_{-d} via ColPivQr + ordered_q_columns.
    let (q_pre_opt, r_minus_d, hat_minus_d, psd_state_opt) = if n_ctrl > 0 {
        // Pre-demeaned weighted column scales (matching FeOlsModel::prepare) so absorbed
        // or collinear control columns are cleanly detected as rank-deficient.
        let mut col_scales = Vec::with_capacity(n_ctrl);
        for &j in &ctrl_indices {
            let mut acc = L2NormAccumulator::new();
            for (pos, &orig_i) in active_indices.iter().enumerate() {
                let v = x_cols_kept[j][orig_i];
                acc.add(sqrt_w.as_ref().map_or(v, |sw| sw[pos] * v));
            }
            let norm = acc.finish();
            col_scales.push(if norm.is_finite() && norm > 0.0 {
                exact_pow2_scale(norm)
            } else {
                1.0
            });
        }
        let mut a_minus_d = Mat::from_fn(n_act, n_ctrl, |i, c| {
            let v = ctrl_tilde[c][i] / col_scales[c];
            sqrt_w.as_ref().map_or(v, |sw| sw[i] * v)
        });
        // Zero out control columns whose post-demeaned scaled 2-norm lies within HDFE CG
        // residual noise so ColPivQr's relative threshold cannot promote pure CG residuals
        // to spurious rank when all controls are absorbed by 2+ way fixed effects.
        if hdfe_opt.is_some() {
            let absorb_tol = (10.0 * config.hdfe_tol).max(1e-9);
            for c in 0..n_ctrl {
                let mut acc = L2NormAccumulator::new();
                for i in 0..n_act {
                    acc.add(a_minus_d[(i, c)]);
                }
                if acc.finish() <= absorb_tol {
                    for i in 0..n_act {
                        a_minus_d[(i, c)] = 0.0;
                    }
                }
            }
        }
        let qr = ColPivQrSolver::factor(a_minus_d.as_ref(), None)?;
        let r_c = qr.rank();
        if r_c == 0 {
            (None, 0, None, None)
        } else {
            let indep = qr.independent_columns();
            let a_indep = Mat::from_fn(n_act, r_c, |i, k| a_minus_d[(i, indep[k])]);
            let q_mat = ordered_q_columns(a_indep.as_ref(), 0..r_c, None)?;
            let hat_opt = if config.stat_kind == RiStatKind::TStat
                && matches!(
                    active_vcov,
                    PanelVcovSpec::HC2 | PanelVcovSpec::HC3 | PanelVcovSpec::HC4
                ) {
                let mut h = vec![0.0_f64; n_act];
                for (i, h_slot) in h.iter_mut().enumerate() {
                    let mut sum_sq = 0.0_f64;
                    for k in 0..r_c {
                        let qik = q_mat[(i, k)];
                        sum_sq += qik * qik;
                    }
                    *h_slot = sum_sq;
                }
                Some(h)
            } else {
                None
            };
            let psd_opt = if need_multiway_psd {
                let indep_scales: Vec<f64> = indep.iter().map(|&c| col_scales[c]).collect();
                let r_eq = mat_mul(q_mat.as_ref().transpose(), a_indep.as_ref())?;
                let r_eq_inv = EquilibratedLu::factor(r_eq.as_ref())?.inverse()?;
                let b_eq_minus_d = mat_mul_t(r_eq_inv.as_ref(), r_eq_inv.as_ref())?;
                let mut b_minus_d = Mat::from_fn(r_c, r_c, |i, j| {
                    (b_eq_minus_d[(i, j)] / indep_scales[i]) / indep_scales[j]
                });
                symmetrize(&mut b_minus_d)?;
                let indep_ctrl_w: Vec<Vec<f64>> = indep
                    .iter()
                    .map(|&c| match &sqrt_w {
                        Some(sw) => ctrl_tilde[c]
                            .iter()
                            .zip(sw.iter())
                            .map(|(&v, &s)| s * v)
                            .collect(),
                        None => ctrl_tilde[c].clone(),
                    })
                    .collect();
                Some(Box::new(MultiWayPsdState {
                    r_eq_inv,
                    indep_scales,
                    b_minus_d,
                    indep_ctrl_w,
                }))
            } else {
                None
            };
            let q_pre = PrevalidatedMat::from_mat(q_mat.as_ref())?;
            (Some(q_pre), r_c, hat_opt, psd_opt)
        }
    } else {
        (None, 0, None, None)
    };

    let ctrl_w_pooled: Option<Vec<Vec<f64>>> = if need_pooled_andrews {
        Some(
            ctrl_tilde
                .iter()
                .map(|col| match &sqrt_w {
                    Some(sw) => col.iter().zip(sw.iter()).map(|(&v, &s)| s * v).collect(),
                    None => col.clone(),
                })
                .collect(),
        )
    } else {
        None
    };

    let rank_full = r_minus_d + 1;
    let df_resid = (n_act as f64) - (rank_full as f64) - (absorbed_dof as f64);
    if df_resid <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "ritest_feols residual degrees of freedom".to_owned(),
            required: rank_full + absorbed_dof + 1,
            actual: n_act,
        });
    }

    // Power-of-two equilibrate y0_tilde BEFORE whitening & projecting out Q_{-d} so extreme
    // outcome scales (up to ~1e300) never overflow inner products.
    let y0_inf = inf_norm(&y0_tilde);
    if !y0_inf.is_finite() {
        return Err(SoError::NumericalInstability(
            "ritest_feols: demeaned outcome is non-finite".to_owned(),
        ));
    }
    let mut y_scale = if y0_inf > 0.0 {
        exact_pow2_scale(y0_inf)
    } else {
        1.0
    };
    let mut e_y_w_scaled: Vec<f64> = match &sqrt_w {
        Some(sw) => y0_tilde
            .iter()
            .zip(sw.iter())
            .map(|(&yi, &s)| s * (yi / y_scale))
            .collect(),
        None => y0_tilde.iter().map(|&yi| yi / y_scale).collect(),
    };
    if let Some(ref q_pre) = q_pre_opt {
        let mut c_y = vec![0.0_f64; r_minus_d];
        let norm_y0 = l2_norm(&e_y_w_scaled);
        if norm_y0 > 0.0 {
            q_pre.mat_vec_t_update(0.0, &mut c_y, 1.0, &e_y_w_scaled)?;
            q_pre.mat_vec_update(1.0, &mut e_y_w_scaled, -1.0, &c_y)?;
            if l2_norm(&e_y_w_scaled) < 0.5 * norm_y0 {
                q_pre.mat_vec_t_update(0.0, &mut c_y, 1.0, &e_y_w_scaled)?;
                q_pre.mat_vec_update(1.0, &mut e_y_w_scaled, -1.0, &c_y)?;
            }
        }
    }
    // Re-equilibrate e_y_w_scaled if projecting out controls reduced its magnitude drastically.
    let ey_inf = inf_norm(&e_y_w_scaled);
    if !ey_inf.is_finite() {
        return Err(SoError::NumericalInstability(
            "ritest_feols: residualized outcome overflowed finite precision".to_owned(),
        ));
    }
    if ey_inf > 0.0 {
        let s2 = exact_pow2_scale(ey_inf);
        let combined = y_scale * s2;
        if s2 != 1.0 && combined.is_finite() && combined > 0.0 {
            for v in &mut e_y_w_scaled {
                *v /= s2;
            }
            y_scale = combined;
        }
    }

    let vcov_1d_opt = if config.stat_kind == RiStatKind::TStat {
        let df_resid_vcov = compute_vcov_df_resid(
            n_act,
            rank_full,
            hdfe_opt.as_ref(),
            &active_vcov,
            config.nested_fe_dof_adjust,
        )?;
        Some(Compiled1DVcov::compile(
            &active_vcov,
            n_act,
            rank_full,
            df_resid,
            df_resid_vcov,
            hat_minus_d,
            psd_state_opt,
            ctrl_w_pooled,
        )?)
    } else {
        None
    };

    let needs_z_raw = vcov_1d_opt
        .as_ref()
        .is_some_and(Compiled1DVcov::needs_z_raw);

    let ctx = FwlContext {
        sqrt_w: sqrt_w.as_deref(),
        q_pre: q_pre_opt.as_ref(),
        e_y_w_scaled: &e_y_w_scaled,
        y_scale,
        degen_norm_tol,
        stat_kind: config.stat_kind,
        vcov_1d: vcov_1d_opt.as_ref(),
        needs_z_raw,
    };

    let group_buf_len = vcov_1d_opt
        .as_ref()
        .map_or(0, Compiled1DVcov::group_buf_len);
    let needs_tstat = config.stat_kind == RiStatKind::TStat;

    // Evaluate the observed (unpermuted) test statistic.
    let mut obs_scratch =
        DrawScratch::new(n_act, r_minus_d, group_buf_len, needs_tstat, needs_z_raw);
    let Some((obs_delta_coef, observed_stat)) =
        ctx.eval_demeaned_draw(&d_tilde_obs, &mut obs_scratch)?
    else {
        // Distinguish collinearity vs zero/invalid SE on the observed sample.
        let mut check_d = match &sqrt_w {
            Some(sw) => d_tilde_obs
                .iter()
                .zip(sw.iter())
                .map(|(&dv, &s)| s * dv)
                .collect::<Vec<f64>>(),
            None => d_tilde_obs.clone(),
        };
        if let Some(ref q_pre) = q_pre_opt {
            let mut c = vec![0.0_f64; r_minus_d];
            q_pre.mat_vec_t_update(0.0, &mut c, 1.0, &check_d)?;
            q_pre.mat_vec_update(1.0, &mut check_d, -1.0, &c)?;
        }
        if l2_norm(&check_d) <= degen_norm_tol {
            return Err(SoError::SingularMatrix(
                "ritest_feols: target regressor is collinear with controls or absorbed fixed effects"
                    .to_owned(),
            ));
        }
        return Err(SoError::NumericalInstability(
            "ritest_feols: observed studentized standard error is zero, undefined, or non-finite"
                .to_owned(),
        ));
    };
    let observed_coef = config.null_value + obs_delta_coef;
    if !observed_coef.is_finite() {
        return Err(SoError::NumericalInstability(
            "ritest_feols: observed coefficient overflowed finite precision".to_owned(),
        ));
    }

    // Check 0-HDFE-pass fast path: Uniform weights + 1-way FE + WithinStrata nested in fe_0.
    let zero_hdfe_fast_path = weights_kept.is_uniform()
        && hdfe_opt.as_ref().is_some_and(|h| {
            h.n_fe_dims == 1
                && h.compact_group_ids(0)
                    .is_some_and(|c0| perm_plan.is_within_strata_nested_in_fe0(c0))
        });

    let n_reps = config.n_reps;
    let seed = config.seed;

    // Execute all B permutations with bit-identical 1T == 4T determinism via counter-keyed SoRng.
    let raw_draws: Vec<Option<f64>> = if hdfe_opt.is_none() || zero_hdfe_fast_path {
        let base_d: &[f64] = if zero_hdfe_fast_path {
            &d_tilde_obs
        } else {
            &d_act
        };
        (0..n_reps)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![0.0_f64; n_act],
                        DrawScratch::new(n_act, r_minus_d, group_buf_len, needs_tstat, needs_z_raw),
                    )
                },
                |(perm_d, scratch), rep_idx| -> SoResult<Option<f64>> {
                    let mut rng = SoRng::replicate_stream(seed, RITEST_DOMAIN_TAG, rep_idx as u64);
                    perm_plan.permute_into(base_d, &mut rng, perm_d, &mut scratch.perm_vals);
                    Ok(ctx
                        .eval_demeaned_draw(perm_d, scratch)?
                        .map(|(_, stat)| stat))
                },
            )
            .collect::<SoResult<Vec<_>>>()?
    } else {
        let Some(ref hdfe) = hdfe_opt else {
            return Err(SoError::NumericalInstability(
                "ritest_feols: missing prepared HDFE state".to_owned(),
            ));
        };
        let mut all_draws: Vec<Option<f64>> = Vec::with_capacity(n_reps);
        let mut batch_start = 0usize;
        while batch_start < n_reps {
            let batch_end = (batch_start + HDFE_BATCH_SIZE).min(n_reps);
            let batch_len = batch_end - batch_start;

            // Deterministically generate batch of permuted active treatment vectors.
            let batch_perm: Vec<Vec<f64>> = (batch_start..batch_end)
                .into_par_iter()
                .map_init(Vec::new, |perm_vals, rep_idx| {
                    let mut rng = SoRng::replicate_stream(seed, RITEST_DOMAIN_TAG, rep_idx as u64);
                    let mut perm_d = vec![0.0_f64; n_act];
                    perm_plan.permute_into(&d_act, &mut rng, &mut perm_d, perm_vals);
                    perm_d
                })
                .collect();
            let batch_refs: Vec<&[f64]> = batch_perm.iter().map(Vec::as_slice).collect();

            // Demean batch via HdfeResult (bounded streaming `for_each_demeaned_slice` when all
            // rows are active, or zero-expansion `demean_active_slices` when singletons/zero-weights
            // reduced the active sample). Both paths execute identical per-column CG/1-way math.
            let demeaned_batch: Vec<Vec<f64>> = if hdfe.n_active == hdfe.n_obs {
                let mut cols_out = Vec::with_capacity(batch_len);
                hdfe.for_each_demeaned_slice(&batch_refs, |_, d_tilde, _, _| {
                    cols_out.push(d_tilde);
                    Ok(())
                })?;
                cols_out
            } else {
                let (cols_out, _, _) = hdfe.demean_active_slices(&batch_refs)?;
                cols_out
            };

            let batch_stats: Vec<Option<f64>> = demeaned_batch
                .par_iter()
                .map_init(
                    || DrawScratch::new(n_act, r_minus_d, group_buf_len, needs_tstat, needs_z_raw),
                    |scratch, d_tilde| -> SoResult<Option<f64>> {
                        Ok(ctx
                            .eval_demeaned_draw(d_tilde, scratch)?
                            .map(|(_, stat)| stat))
                    },
                )
                .collect::<SoResult<Vec<_>>>()?;
            all_draws.extend(batch_stats);
            batch_start = batch_end;
        }
        all_draws
    };

    // Aggregate valid draws in deterministic replication order.
    let mut valid_draws: Vec<f64> = if config.store_draws {
        Vec::with_capacity(n_reps)
    } else {
        Vec::new()
    };
    let mut n_reps_valid = 0usize;
    let mut n_extreme = 0usize;
    let abs_obs = observed_stat.abs();
    let tie_tol = 64.0 * f64::EPSILON * abs_obs.max(1.0);
    let threshold = abs_obs - tie_tol;

    for stat in raw_draws.into_iter().flatten() {
        n_reps_valid += 1;
        if stat.abs() >= threshold {
            n_extreme += 1;
        }
        if config.store_draws {
            valid_draws.push(stat);
        }
    }

    if n_reps_valid == 0 {
        return Err(SoError::SingularMatrix(
            "ritest_feols: all permutation draws were degenerate (collinear with controls or fixed effects)"
                .to_owned(),
        ));
    }

    let n_degenerate_skipped = n_reps - n_reps_valid;
    let k_num = 1 + n_extreme;
    let n_den = n_reps_valid + 1;
    let p_value = (k_num as f64) / (n_den as f64);
    let mc_se = (p_value * (1.0 - p_value) / (n_den as f64)).max(0.0).sqrt();
    let p_value_ci = clopper_pearson_ci(k_num, n_den, config.alpha)?;

    Ok(RiTestResult {
        observed_stat,
        observed_coef,
        p_value,
        mc_se,
        p_value_ci,
        n_reps_requested: n_reps,
        n_reps_valid,
        n_degenerate_skipped,
        stat_kind: config.stat_kind,
        null_value: config.null_value,
        draws: config.store_draws.then_some(valid_draws),
    })
}

/// Convenience entry point for randomization inference on linear OLS / WLS models with no
/// absorbed fixed effects (`fe_groups = &[]`).
///
/// Delegates directly to [`ritest_feols`].
///
/// # Errors
///
/// Propagates any validation, singularity, or numerical error from [`ritest_feols`].
pub fn ritest_ols(y: &[f64], x: MatRef<'_, f64>, config: &RiTestConfig) -> SoResult<RiTestResult> {
    ritest_feols(y, x, &[], config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::panel::{FeOlsConfig, FeOlsModel};
    use so_core::HacKernel;
    use so_linalg::{mat_ref_col_major, mat_ref_row_major};

    /// Independent naive textbook full-refit randomization inference loop using `FeOlsModel::fit`
    /// on every permutation draw. Shares ZERO fast-FWL projection code with `ritest_feols`.
    fn naive_full_refit_ritest(
        y: &[f64],
        x: MatRef<'_, f64>,
        fe_groups: &[&[usize]],
        config: &RiTestConfig,
    ) -> SoResult<RiTestResult> {
        let n_raw = x.nrows();
        let p = x.ncols();
        let fe_cfg = FeOlsConfig {
            vcov: config.vcov.clone(),
            weights: config.weights.clone(),
            missing: config.missing,
            drop_singletons: config.drop_singletons,
            nested_fe_dof_adjust: config.nested_fe_dof_adjust,
            hdfe_tol: config.hdfe_tol,
            hdfe_max_iter: config.hdfe_max_iter,
            alpha: config.alpha,
            col_names: None,
        };
        let obs_fit = FeOlsModel::fit(y, x, fe_groups, &fe_cfg)?;
        let obs_coef = obs_fit.coefficients[config.target_col];
        let obs_stat = match config.stat_kind {
            RiStatKind::Coef => obs_coef - config.null_value,
            RiStatKind::TStat => {
                (obs_coef - config.null_value) / obs_fit.std_errors[config.target_col]
            }
        };

        // Determine active rows matching `obs_fit.active_mask`.
        let active_orig: Vec<usize> = obs_fit
            .active_mask
            .iter()
            .enumerate()
            .filter_map(|(i, &keep)| keep.then_some(i))
            .collect();
        let n_act = active_orig.len();
        let d_act: Vec<f64> = active_orig
            .iter()
            .map(|&i| x[(i, config.target_col)])
            .collect();
        let y0_act: Vec<f64> = active_orig
            .iter()
            .zip(d_act.iter())
            .map(|(&i, &di)| y[i] - config.null_value * di)
            .collect();
        let fe_act: Vec<Vec<usize>> = fe_groups
            .iter()
            .map(|g| active_orig.iter().map(|&i| g[i]).collect())
            .collect();
        let fe_act_refs: Vec<&[usize]> = fe_act.iter().map(Vec::as_slice).collect();
        let weights_act = config.weights.select_rows(&active_orig)?;
        let vcov_act = config.vcov.subset(&active_orig, n_raw)?;
        let act_fe_cfg = FeOlsConfig {
            vcov: vcov_act,
            weights: weights_act,
            missing: MissingPolicy::Raise,
            drop_singletons: false,
            nested_fe_dof_adjust: config.nested_fe_dof_adjust,
            hdfe_tol: config.hdfe_tol,
            hdfe_max_iter: config.hdfe_max_iter,
            alpha: config.alpha,
            col_names: None,
        };

        let perm_plan = CompiledPermPlan::compile(&config.scheme, &active_orig, &d_act)?;

        let mut draws = Vec::new();
        let mut perm_d = vec![0.0_f64; n_act];
        let mut scratch_vals = Vec::new();
        let mut n_extreme = 0usize;
        let abs_obs = obs_stat.abs();
        let tie_tol = 64.0 * f64::EPSILON * abs_obs.max(1.0);

        for rep_idx in 0..config.n_reps {
            let mut rng = SoRng::replicate_stream(config.seed, RITEST_DOMAIN_TAG, rep_idx as u64);
            perm_plan.permute_into(&d_act, &mut rng, &mut perm_d, &mut scratch_vals);

            let x_perm = Mat::from_fn(n_act, p, |r, c| {
                if c == config.target_col {
                    perm_d[r]
                } else {
                    x[(active_orig[r], c)]
                }
            });
            // Regress y0 + null_value * d_perm on [X_{-d}, d_perm, FE], testing H0: beta_d = null_value.
            let y_perm: Vec<f64> = y0_act
                .iter()
                .zip(perm_d.iter())
                .map(|(&y0i, &di)| y0i + config.null_value * di)
                .collect();

            if let Ok(fit_b) = FeOlsModel::fit(&y_perm, x_perm.as_ref(), &fe_act_refs, &act_fe_cfg)
            {
                if fit_b.rank < obs_fit.rank {
                    continue;
                }
                let coef_b = fit_b.coefficients[config.target_col];
                let stat_b = match config.stat_kind {
                    RiStatKind::Coef => coef_b - config.null_value,
                    RiStatKind::TStat => {
                        let se_b = fit_b.std_errors[config.target_col];
                        if !se_b.is_finite() || se_b <= 0.0 {
                            continue;
                        }
                        (coef_b - config.null_value) / se_b
                    }
                };
                if stat_b.abs() >= abs_obs - tie_tol {
                    n_extreme += 1;
                }
                draws.push(stat_b);
            }
        }

        let n_valid = draws.len();
        let p_value = ((1 + n_extreme) as f64) / ((n_valid + 1) as f64);
        let mc_se = (p_value * (1.0 - p_value) / ((n_valid + 1) as f64))
            .max(0.0)
            .sqrt();
        let p_value_ci = clopper_pearson_ci(1 + n_extreme, n_valid + 1, config.alpha)?;

        Ok(RiTestResult {
            observed_stat: obs_stat,
            observed_coef: obs_coef,
            p_value,
            mc_se,
            p_value_ci,
            n_reps_requested: config.n_reps,
            n_reps_valid: n_valid,
            n_degenerate_skipped: config.n_reps - n_valid,
            stat_kind: config.stat_kind,
            null_value: config.null_value,
            draws: config.store_draws.then_some(draws),
        })
    }

    /// Build a realistic 48-row panel dataset (12 clusters x 4 obs, 3 strata x 4 clusters,
    /// 2-way FE with non-trivial controls and analytic weights).
    #[allow(
        clippy::type_complexity,
        reason = "compact test fixture returning panel vectors and design matrix"
    )]
    fn make_panel_fixture() -> (
        Vec<f64>,
        Mat<f64>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
        Vec<f64>,
    ) {
        let n = 48usize;
        let mut strata = Vec::with_capacity(n);
        let mut clusters = Vec::with_capacity(n);
        let mut fe_firm = Vec::with_capacity(n);
        let mut fe_year = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, 3);
        let mut y = Vec::with_capacity(n);

        // 12 clusters (0..12), 4 obs each; strata = cluster / 4 (3 strata, 4 clusters each).
        // Cluster-constant binary treatment d = cluster % 2 (2 treated, 2 control per stratum).
        for i in 0..n {
            let cl = i / 4;
            let st = cl / 4;
            let t = i % 4;
            let firm = cl;
            let d = if cl % 2 == 0 { 1.0 } else { 0.0 };
            let fi = (i as f64) + 1.0;
            let x1 = (0.37 * fi).sin() + 0.25 * (st as f64);
            let x2 = (0.53 * fi).cos() - 0.15 * (t as f64);
            let eps = 0.4 * (0.91 * fi).sin() + 0.2 * (1.27 * fi).cos();
            let yi =
                1.5 + 0.75 * d - 0.6 * x1 + 0.4 * x2 + 0.3 * (firm as f64) - 0.2 * (t as f64) + eps;
            let wi = 0.5 + ((i * 7 + 3) % 11) as f64 * 0.25;

            strata.push(st);
            clusters.push(cl);
            fe_firm.push(firm);
            fe_year.push(t);
            weights.push(wi);
            x[(i, 0)] = x1;
            x[(i, 1)] = d;
            x[(i, 2)] = x2;
            y.push(yi);
        }
        (y, x, fe_firm, fe_year, strata, clusters, weights)
    }

    fn assert_ritest_close(fast: &RiTestResult, naive: &RiTestResult, tol: f64, label: &str) {
        assert_eq!(
            fast.n_reps_valid, naive.n_reps_valid,
            "{label}: n_reps_valid"
        );
        assert_eq!(
            fast.n_degenerate_skipped, naive.n_degenerate_skipped,
            "{label}: n_degenerate_skipped"
        );
        assert!(
            (fast.observed_coef - naive.observed_coef).abs() <= tol,
            "{label}: observed_coef diff = {:.3e}",
            (fast.observed_coef - naive.observed_coef).abs()
        );
        assert!(
            (fast.observed_stat - naive.observed_stat).abs() <= tol,
            "{label}: observed_stat diff = {:.3e}",
            (fast.observed_stat - naive.observed_stat).abs()
        );
        assert!(
            (fast.p_value - naive.p_value).abs() <= 1e-15,
            "{label}: p_value {} vs {}",
            fast.p_value,
            naive.p_value
        );
        assert!(
            (fast.mc_se - naive.mc_se).abs() <= 1e-15,
            "{label}: mc_se {} vs {}",
            fast.mc_se,
            naive.mc_se
        );
        if let (Some(fd), Some(nd)) = (&fast.draws, &naive.draws) {
            assert_eq!(fd.len(), nd.len(), "{label}: draws len");
            for (idx, (&a, &b)) in fd.iter().zip(nd.iter()).enumerate() {
                let err = (a - b).abs();
                let scale = a.abs().max(b.abs()).max(1.0);
                assert!(
                    err <= tol * scale,
                    "{label}: draw[{idx}] mismatch fast={a:.15e} naive={b:.15e} err={err:.3e}"
                );
            }
        }
    }

    #[test]
    fn fast_fwl_matches_naive_full_refit_all_schemes_vcovs_and_nonzero_null() -> SoResult<()> {
        let (y, x, fe_firm, fe_year, strata, clusters, weights) = make_panel_fixture();

        // Build an individual-varying treatment version for Unrestricted and WithinStrata with 2-way FE.
        let mut x_indiv = x.clone();
        for i in 0..x.nrows() {
            x_indiv[(i, 1)] = if (i + (i / 4)) % 2 == 0 { 1.0 } else { 0.0 };
        }

        let cases: Vec<(
            &str,
            &Mat<f64>,
            Vec<&[usize]>,
            RiPermutationScheme,
            RiStatKind,
            PanelVcovSpec,
            Weights,
            f64,
        )> = vec![
            (
                "unrestricted_2way_coef_null0",
                &x_indiv,
                vec![fe_firm.as_slice(), fe_year.as_slice()],
                RiPermutationScheme::Unrestricted,
                RiStatKind::Coef,
                PanelVcovSpec::Homoskedastic,
                Weights::Uniform,
                0.0,
            ),
            (
                "unrestricted_2way_tstat_homosked_null_nonzero",
                &x_indiv,
                vec![fe_firm.as_slice(), fe_year.as_slice()],
                RiPermutationScheme::Unrestricted,
                RiStatKind::TStat,
                PanelVcovSpec::Homoskedastic,
                Weights::Uniform,
                0.5,
            ),
            (
                "within_strata_fastpath_1way_hc0",
                &x_indiv,
                vec![strata.as_slice()],
                RiPermutationScheme::WithinStrata {
                    strata: strata.clone(),
                },
                RiStatKind::TStat,
                PanelVcovSpec::HC0,
                Weights::Uniform,
                -0.25,
            ),
            (
                "within_strata_2way_hc1_weighted",
                &x_indiv,
                vec![fe_firm.as_slice(), fe_year.as_slice()],
                RiPermutationScheme::WithinStrata {
                    strata: strata.clone(),
                },
                RiStatKind::TStat,
                PanelVcovSpec::HC1,
                Weights::Analytic(weights.clone()),
                0.35,
            ),
            (
                "cluster_1way_fe_year_crv1",
                &x,
                vec![fe_year.as_slice()],
                RiPermutationScheme::Cluster {
                    clusters: clusters.clone(),
                },
                RiStatKind::TStat,
                PanelVcovSpec::OneWayCluster {
                    clusters: clusters.clone(),
                    small_sample_correction: true,
                },
                Weights::Uniform,
                0.0,
            ),
            (
                "within_strata_and_cluster_crv1_nonzero_null_weighted",
                &x,
                vec![strata.as_slice(), fe_year.as_slice()],
                RiPermutationScheme::WithinStrataAndCluster {
                    strata: strata.clone(),
                    clusters: clusters.clone(),
                },
                RiStatKind::TStat,
                PanelVcovSpec::OneWayCluster {
                    clusters: clusters.clone(),
                    small_sample_correction: true,
                },
                Weights::Sampling(weights.clone()),
                0.75,
            ),
            (
                "unabsorbed_ols_hc3_nonzero_null",
                &x_indiv,
                vec![],
                RiPermutationScheme::Unrestricted,
                RiStatKind::TStat,
                PanelVcovSpec::HC3,
                Weights::Uniform,
                0.4,
            ),
            (
                "unabsorbed_ols_hc2_and_hc4_and_multiway",
                &x,
                vec![],
                RiPermutationScheme::Cluster {
                    clusters: clusters.clone(),
                },
                RiStatKind::TStat,
                PanelVcovSpec::MultiWayCluster {
                    clusters: vec![clusters.clone(), fe_year.clone()],
                    small_sample_correction: true,
                    clip_psd: true,
                },
                Weights::Uniform,
                0.2,
            ),
        ];

        for (label, x_mat, fe_refs, scheme, stat_kind, vcov, w, null_value) in cases {
            let cfg = RiTestConfig {
                target_col: 1,
                null_value,
                n_reps: 39,
                seed: 202604,
                scheme,
                stat_kind,
                vcov,
                weights: w,
                hdfe_tol: 1e-13,
                store_draws: true,
                ..RiTestConfig::default()
            };
            let fast = ritest_feols(&y, x_mat.as_ref(), &fe_refs, &cfg)?;
            let naive = naive_full_refit_ritest(&y, x_mat.as_ref(), &fe_refs, &cfg)?;
            assert_ritest_close(&fast, &naive, 1e-12, label);
            assert!(
                fast.p_value_ci.0 <= fast.p_value && fast.p_value <= fast.p_value_ci.1,
                "{label}: CI {:?} does not bracket p={}",
                fast.p_value_ci,
                fast.p_value
            );
        }
        Ok(())
    }

    #[test]
    fn exact_permutation_enumeration_small_2x2_design() -> SoResult<()> {
        // 6 observations with 3 treated (d=1) and 3 control (d=0), strictly separated outcomes:
        // y = [10, 11, 12, 1, 2, 3], X = [1, d].
        // Out of C(6, 3) = 20 distinct assignments, only 2 (all-high vs all-low, and its exact
        // mirror image) achieve |diff| == 9.0, so the true two-sided exact permutation p-value
        // is 2 / 20 = 0.10.
        let y = [10.0, 11.0, 12.0, 1.0, 2.0, 3.0];
        let x = Mat::from_fn(6, 2, |i, j| {
            if j == 0 {
                1.0
            } else if i < 3 {
                1.0
            } else {
                0.0
            }
        });
        let cfg = RiTestConfig {
            target_col: 1,
            null_value: 0.0,
            n_reps: 4999,
            seed: 42,
            scheme: RiPermutationScheme::Unrestricted,
            stat_kind: RiStatKind::Coef,
            store_draws: true,
            ..RiTestConfig::default()
        };
        let res = ritest_ols(&y, x.as_ref(), &cfg)?;
        assert!((res.observed_coef - 9.0).abs() < 1e-12);
        assert!((res.observed_stat - 9.0).abs() < 1e-12);
        assert!(
            res.p_value_ci.0 <= 0.10 && 0.10 <= res.p_value_ci.1,
            "95% CI {:?} should cover true exact p=0.10 (got p={})",
            res.p_value_ci,
            res.p_value
        );
        assert!(
            (res.p_value - 0.10).abs() < 0.02,
            "MC p-value {} too far from exact 0.10",
            res.p_value
        );
        Ok(())
    }

    #[test]
    fn invariance_i1_analytic_and_sampling_weight_scaling() -> SoResult<()> {
        let (y, x, fe_firm, fe_year, strata, clusters, weights) = make_panel_fixture();
        let w8: Vec<f64> = weights.iter().map(|&w| 8.0 * w).collect();
        let w75: Vec<f64> = weights.iter().map(|&w| 7.5 * w).collect();

        for is_sampling in [false, true] {
            let mk_w = |v: Vec<f64>| {
                if is_sampling {
                    Weights::Sampling(v)
                } else {
                    Weights::Analytic(v)
                }
            };
            let base_cfg = RiTestConfig {
                target_col: 1,
                null_value: 0.25,
                n_reps: 59,
                seed: 777,
                scheme: RiPermutationScheme::WithinStrataAndCluster {
                    strata: strata.clone(),
                    clusters: clusters.clone(),
                },
                stat_kind: RiStatKind::TStat,
                vcov: PanelVcovSpec::OneWayCluster {
                    clusters: clusters.clone(),
                    small_sample_correction: true,
                },
                weights: mk_w(weights.clone()),
                hdfe_tol: 1e-13,
                store_draws: true,
                ..RiTestConfig::default()
            };
            let mut cfg8 = base_cfg.clone();
            cfg8.weights = mk_w(w8.clone());
            let mut cfg75 = base_cfg.clone();
            cfg75.weights = mk_w(w75.clone());

            let r_base = ritest_feols(&y, x.as_ref(), &[&fe_year], &base_cfg)?;
            let r_8 = ritest_feols(&y, x.as_ref(), &[&fe_year], &cfg8)?;
            let r_75 = ritest_feols(&y, x.as_ref(), &[&fe_year], &cfg75)?;

            // 8.0x: exact 0-ULP bit identity.
            assert_eq!(r_base.observed_coef.to_bits(), r_8.observed_coef.to_bits());
            assert_eq!(r_base.observed_stat.to_bits(), r_8.observed_stat.to_bits());
            assert_eq!(r_base.p_value.to_bits(), r_8.p_value.to_bits());
            let d_base = r_base.draws.as_ref().expect("draws stored");
            let d_8 = r_8.draws.as_ref().expect("draws stored");
            let d_75 = r_75.draws.as_ref().expect("draws stored");
            for (i, (&a, &b)) in d_base.iter().zip(d_8.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "8.0x 0-ULP mismatch at draw {i}");
            }

            // 7.5x: <= 1e-12 invariance.
            assert!((r_base.observed_coef - r_75.observed_coef).abs() <= 1e-12);
            assert!((r_base.observed_stat - r_75.observed_stat).abs() <= 1e-12);
            assert_eq!(r_base.p_value, r_75.p_value);
            for (i, (&a, &b)) in d_base.iter().zip(d_75.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "7.5x mismatch at draw {i}: {a} vs {b}"
                );
            }
        }
        let _ = fe_firm;
        Ok(())
    }

    #[test]
    fn invariance_i4_bit_identity_1t_vs_4t_and_row_major_vs_col_major() -> SoResult<()> {
        let (y, x, fe_firm, fe_year, strata, _, _) = make_panel_fixture();
        let mut x_indiv = x.clone();
        for i in 0..x.nrows() {
            x_indiv[(i, 1)] = if (i + (i / 4)) % 2 == 0 { 1.0 } else { 0.0 };
        }
        let n = x_indiv.nrows();
        let p = x_indiv.ncols();
        let row_buf: Vec<f64> = (0..n)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| x_indiv[(i, j)])
            .collect();
        let col_buf: Vec<f64> = (0..p)
            .flat_map(|j| (0..n).map(move |i| (i, j)))
            .map(|(i, j)| x_indiv[(i, j)])
            .collect();
        let x_rm = mat_ref_row_major(&row_buf, n, p)?;
        let x_cm = mat_ref_col_major(&col_buf, n, p)?;

        let cfg = RiTestConfig {
            target_col: 1,
            null_value: 0.1,
            n_reps: 199,
            seed: 98765,
            scheme: RiPermutationScheme::WithinStrata {
                strata: strata.clone(),
            },
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::HC1,
            store_draws: true,
            ..RiTestConfig::default()
        };

        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1T pool");
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4T pool");

        let r_1t_cm = pool_1.install(|| ritest_feols(&y, x_cm, &[&fe_firm, &fe_year], &cfg))?;
        let r_4t_cm = pool_4.install(|| ritest_feols(&y, x_cm, &[&fe_firm, &fe_year], &cfg))?;
        let r_4t_rm = pool_4.install(|| ritest_feols(&y, x_rm, &[&fe_firm, &fe_year], &cfg))?;

        for (label, rhs) in [("1T vs 4T", &r_4t_cm), ("ColMajor vs RowMajor", &r_4t_rm)] {
            assert_eq!(
                r_1t_cm.observed_stat.to_bits(),
                rhs.observed_stat.to_bits(),
                "{label}: observed_stat bits"
            );
            assert_eq!(
                r_1t_cm.observed_coef.to_bits(),
                rhs.observed_coef.to_bits(),
                "{label}: observed_coef bits"
            );
            assert_eq!(
                r_1t_cm.p_value.to_bits(),
                rhs.p_value.to_bits(),
                "{label}: p_value bits"
            );
            let a = r_1t_cm.draws.as_ref().expect("draws");
            let b = rhs.draws.as_ref().expect("draws");
            assert_eq!(a.len(), b.len());
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "{label}: draw[{i}] bit mismatch"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn negative_guards_n1_n6_n8_and_config_bounds() -> SoResult<()> {
        let (y, x, fe_firm, fe_year, strata, clusters, _) = make_panel_fixture();
        let n = y.len();

        // n_reps < 19 refused.
        let cfg_small = RiTestConfig {
            target_col: 1,
            n_reps: 18,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_small),
            Err(SoError::InvalidInput(_))
        ));

        // Non-finite null_value and invalid alpha refused.
        let cfg_nan_null = RiTestConfig {
            target_col: 1,
            null_value: f64::NAN,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_nan_null),
            Err(SoError::NonFiniteInput { .. })
        ));
        let cfg_bad_alpha = RiTestConfig {
            target_col: 1,
            alpha: 1.0,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_bad_alpha),
            Err(SoError::InvalidInput(_))
        ));

        // MissingPolicy::Propagate refused.
        let cfg_prop = RiTestConfig {
            target_col: 1,
            missing: MissingPolicy::Propagate,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_prop),
            Err(SoError::InvalidInput(_))
        ));

        // N8: ±Inf refused even under MissingPolicy::Omit.
        let mut y_inf = y.clone();
        y_inf[3] = f64::INFINITY;
        let cfg_omit = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            missing: MissingPolicy::Omit,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y_inf, x.as_ref(), &cfg_omit),
            Err(SoError::NonFiniteInput { .. })
        ));

        // MissingPolicy::Omit cleanly drops NaN rows and succeeds.
        let mut y_nan = y.clone();
        y_nan[0] = f64::NAN;
        let ok_omit = ritest_ols(&y_nan, x.as_ref(), &cfg_omit)?;
        assert_eq!(ok_omit.n_reps_valid, 19);

        // N6: Weights::Frequency refused with UnsupportedOperation.
        let cfg_freq = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            weights: Weights::Frequency(vec![2.0; n]),
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_freq),
            Err(SoError::UnsupportedOperation(_))
        ));

        // N6: Cluster permutation with non-constant target d within cluster refused.
        let mut x_vary = x.clone();
        x_vary[(0, 1)] = 0.0; // cluster 0 originally had all 1.0
        let cfg_cl_vary = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            scheme: RiPermutationScheme::Cluster {
                clusters: clusters.clone(),
            },
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x_vary.as_ref(), &cfg_cl_vary),
            Err(SoError::InvalidInput(_))
        ));

        // WithinStrataAndCluster with cluster crossing strata refused.
        let mut bad_strata = strata.clone();
        bad_strata[0] = 2; // cluster 0 now spans strata 0 and 2
        let cfg_cross = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            scheme: RiPermutationScheme::WithinStrataAndCluster {
                strata: bad_strata,
                clusters: clusters.clone(),
            },
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_cross),
            Err(SoError::InvalidInput(_))
        ));

        // WithinStrata with zero within-stratum variation in d refused (d is constant within cluster).
        let cfg_no_var = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            scheme: RiPermutationScheme::WithinStrata {
                strata: clusters.clone(),
            },
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y, x.as_ref(), &cfg_no_var),
            Err(SoError::InvalidInput(_))
        ));

        // N1: Absorbed-FE HC2 / HC3 / HC4 refused under RiStatKind::TStat.
        for hc in [PanelVcovSpec::HC2, PanelVcovSpec::HC3, PanelVcovSpec::HC4] {
            let cfg_n1 = RiTestConfig {
                target_col: 1,
                n_reps: 19,
                stat_kind: RiStatKind::TStat,
                vcov: hc,
                ..RiTestConfig::default()
            };
            assert!(matches!(
                ritest_feols(&y, x.as_ref(), &[&fe_firm, &fe_year], &cfg_n1),
                Err(SoError::UnsupportedOperation(_))
            ));
        }

        // HAC with interior NaN omission refused under TStat.
        let mut y_int_nan = y.clone();
        y_int_nan[10] = f64::NAN;
        let cfg_hac_int = RiTestConfig {
            target_col: 1,
            n_reps: 19,
            missing: MissingPolicy::Omit,
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::Hac {
                kernel: HacKernel::Bartlett,
                lags: Some(2),
            },
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y_int_nan, x.as_ref(), &cfg_hac_int),
            Err(SoError::InvalidInput(_))
        ));

        Ok(())
    }

    #[test]
    fn single_regressor_and_driscoll_kraay_and_degenerate_skip() -> SoResult<()> {
        let (y, x, _, fe_year, _, clusters, _) = make_panel_fixture();
        // p == 1 (no controls X_{-d}) + DriscollKraay matches naive full refit.
        let x1 = Mat::from_fn(x.nrows(), 1, |i, _| x[(i, 1)]);
        let cfg_dk = RiTestConfig {
            target_col: 0,
            null_value: 0.0,
            n_reps: 29,
            seed: 1234,
            scheme: RiPermutationScheme::Cluster {
                clusters: clusters.clone(),
            },
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::DriscollKraay {
                time_ids: fe_year.clone(),
                lags: Some(1),
            },
            store_draws: true,
            ..RiTestConfig::default()
        };
        let fast = ritest_ols(&y, x1.as_ref(), &cfg_dk)?;
        let naive = naive_full_refit_ritest(&y, x1.as_ref(), &[], &cfg_dk)?;
        assert_ritest_close(&fast, &naive, 1e-12, "p1_driscoll_kraay");

        // Degenerate draw skipping: 6 rows, 1-way FE with three pairs [0,0,1,1,2,2],
        // d = [1,0,1,0,0,0] (two 1s and four 0s). Whenever both 1s land in the same pair
        // (probability 3/15 = 20%), d^{(b)} is completely absorbed by the FE and skipped cleanly.
        let y_s = [3.0, 1.0, 5.0, 2.0, 4.0, 1.5];
        let fe_s = [0, 0, 1, 1, 2, 2];
        let x_s = Mat::from_fn(6, 1, |i, _| if i == 0 || i == 2 { 1.0 } else { 0.0 });
        let cfg_deg = RiTestConfig {
            target_col: 0,
            null_value: 0.0,
            n_reps: 99,
            seed: 55,
            scheme: RiPermutationScheme::Unrestricted,
            stat_kind: RiStatKind::Coef,
            store_draws: true,
            ..RiTestConfig::default()
        };
        let res_deg = ritest_feols(&y_s, x_s.as_ref(), &[&fe_s], &cfg_deg)?;
        assert!(res_deg.n_degenerate_skipped > 0);
        assert_eq!(res_deg.n_reps_valid + res_deg.n_degenerate_skipped, 99);
        assert!(res_deg.p_value.is_finite() && (0.0..=1.0).contains(&res_deg.p_value));

        // Verify extreme magnitude scale invariance (1e±140 on d) and `from_feols_config`.
        let fe_cfg = FeOlsConfig {
            vcov: PanelVcovSpec::HC1,
            ..FeOlsConfig::default()
        };
        let mut cfg_scale = RiTestConfig::from_feols_config(&fe_cfg, 1);
        cfg_scale.n_reps = 29;
        cfg_scale.seed = 31415;
        cfg_scale.store_draws = true;
        let x_base = Mat::from_fn(x.nrows(), x.ncols(), |i, j| x[(i, j)]);
        let x_hi = Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
            if j == 1 { 1e140 * x[(i, j)] } else { x[(i, j)] }
        });
        let x_lo = Mat::from_fn(x.nrows(), x.ncols(), |i, j| {
            if j == 1 {
                1e-140 * x[(i, j)]
            } else {
                x[(i, j)]
            }
        });
        let r_base = ritest_ols(&y, x_base.as_ref(), &cfg_scale)?;
        let r_hi = ritest_ols(&y, x_hi.as_ref(), &cfg_scale)?;
        let r_lo = ritest_ols(&y, x_lo.as_ref(), &cfg_scale)?;
        assert!((r_base.observed_stat - r_hi.observed_stat).abs() <= 1e-12);
        assert!((r_base.observed_stat - r_lo.observed_stat).abs() <= 1e-12);
        assert_eq!(r_base.p_value, r_hi.p_value);
        assert_eq!(r_base.p_value, r_lo.p_value);

        // Unbalanced 2-way FE CG-noise absorption guard:
        // (1) All-FE-absorbed target d = a_firm + b_year returns SingularMatrix even at default tol=1e-10.
        // (2) All-FE-absorbed control column x_ctrl = a_firm + b_year is zeroed (r_{-d}=0), matching
        //     the model without x_ctrl to machine precision.
        let firm_u = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2];
        let year_u = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2];
        let y_u: Vec<f64> = (0..11)
            .map(|i| {
                1.0 + 0.5 * (firm_u[i] as f64) - 0.3 * (year_u[i] as f64) + 0.2 * (i as f64).sin()
            })
            .collect();
        let x_abs_d = Mat::from_fn(11, 1, |i, _| {
            (firm_u[i] as f64) * 1.5 + (year_u[i] as f64) * 2.0
        });
        let cfg_abs = RiTestConfig {
            target_col: 0,
            n_reps: 19,
            seed: 7,
            stat_kind: RiStatKind::TStat,
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_feols(&y_u, x_abs_d.as_ref(), &[&firm_u, &year_u], &cfg_abs),
            Err(SoError::SingularMatrix(_))
        ));

        let d_u = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let x_with_abs_ctrl = Mat::from_fn(11, 2, |i, j| {
            if j == 0 {
                (firm_u[i] as f64) * 1.5 + (year_u[i] as f64) * 2.0
            } else {
                d_u[i]
            }
        });
        let x_only_d = Mat::from_fn(11, 1, |i, _| d_u[i]);
        let r_with_ctrl = ritest_feols(
            &y_u,
            x_with_abs_ctrl.as_ref(),
            &[&firm_u, &year_u],
            &RiTestConfig {
                target_col: 1,
                ..cfg_abs.clone()
            },
        )?;
        let r_only_d = ritest_feols(&y_u, x_only_d.as_ref(), &[&firm_u, &year_u], &cfg_abs)?;
        assert!((r_with_ctrl.observed_coef - r_only_d.observed_coef).abs() <= 1e-12);
        assert!((r_with_ctrl.observed_stat - r_only_d.observed_stat).abs() <= 1e-12);
        assert_eq!(r_with_ctrl.p_value, r_only_d.p_value);
        Ok(())
    }

    #[test]
    fn phase_c_round1_regressions_s1_to_s4() -> SoResult<()> {
        // S1: Indefinite MultiWayCluster { clip_psd: true } with p >= 2 matches full p x p
        // FeOlsModel nearest_psd(0.0) eigenvalue projection to 1e-12 on observed_stat and draws.
        let mut rng = SoRng::seed(7);
        let n_s1 = 12usize;
        let firms_s1: Vec<usize> = (0..n_s1).map(|i| i / 4).collect();
        let years_s1: Vec<usize> = (0..n_s1).map(|i| i % 4).collect();
        let d_firm_vals = [1.0, 0.0, 1.0];
        let mut x_s1 = Mat::<f64>::zeros(n_s1, 2);
        let mut y_s1 = Vec::with_capacity(n_s1);
        for i in 0..n_s1 {
            x_s1[(i, 0)] = rng.standard_normal();
            x_s1[(i, 1)] = d_firm_vals[firms_s1[i]];
            y_s1.push(rng.standard_normal());
        }
        let cfg_s1 = RiTestConfig {
            target_col: 1,
            null_value: 0.15,
            n_reps: 29,
            seed: 101,
            scheme: RiPermutationScheme::Cluster {
                clusters: firms_s1.clone(),
            },
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::MultiWayCluster {
                clusters: vec![firms_s1, years_s1],
                small_sample_correction: true,
                clip_psd: true,
            },
            store_draws: true,
            ..RiTestConfig::default()
        };
        let fast_s1 = ritest_ols(&y_s1, x_s1.as_ref(), &cfg_s1)?;
        let naive_s1 = naive_full_refit_ritest(&y_s1, x_s1.as_ref(), &[], &cfg_s1)?;
        assert_ritest_close(&fast_s1, &naive_s1, 1e-12, "S1_multiway_clip_psd");

        // S2: Pooled p-column Andrews (1991) automatic bandwidth for Hac { lags: None } and
        // DriscollKraay { lags: None } when p >= 2 matches FeOlsModel / naive_full_refit to 1e-12.
        let mut rng2 = SoRng::seed(19);
        let n_s2 = 60usize;
        let mut x_s2 = Mat::<f64>::zeros(n_s2, 2);
        let mut y_s2 = Vec::with_capacity(n_s2);
        let mut u_prev = 0.0_f64;
        for t in 0..n_s2 {
            let x0 = 20.0 * rng2.standard_normal();
            let d = if t < 30 { 0.0 } else { 1.0 };
            let u = 0.85 * u_prev + rng2.standard_normal();
            u_prev = u;
            x_s2[(t, 0)] = x0;
            x_s2[(t, 1)] = d;
            y_s2.push(0.5 * d - 0.1 * x0 + u);
        }
        let cfg_s2_hac = RiTestConfig {
            target_col: 1,
            null_value: 0.0,
            n_reps: 29,
            seed: 202,
            scheme: RiPermutationScheme::Unrestricted,
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::Hac {
                kernel: HacKernel::Bartlett,
                lags: None,
            },
            store_draws: true,
            ..RiTestConfig::default()
        };
        let fast_s2_hac = ritest_ols(&y_s2, x_s2.as_ref(), &cfg_s2_hac)?;
        let naive_s2_hac = naive_full_refit_ritest(&y_s2, x_s2.as_ref(), &[], &cfg_s2_hac)?;
        assert_ritest_close(&fast_s2_hac, &naive_s2_hac, 1e-12, "S2_hac_auto_bw");

        // DriscollKraay { lags: None } with p >= 2 (3 units x 20 periods).
        let time_s2: Vec<usize> = (0..n_s2).map(|i| i % 20).collect();
        let cfg_s2_dk = RiTestConfig {
            target_col: 1,
            null_value: 0.1,
            n_reps: 29,
            seed: 303,
            scheme: RiPermutationScheme::Unrestricted,
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::DriscollKraay {
                time_ids: time_s2,
                lags: None,
            },
            store_draws: true,
            ..RiTestConfig::default()
        };
        let fast_s2_dk = ritest_ols(&y_s2, x_s2.as_ref(), &cfg_s2_dk)?;
        let naive_s2_dk = naive_full_refit_ritest(&y_s2, x_s2.as_ref(), &[], &cfg_s2_dk)?;
        assert_ritest_close(&fast_s2_dk, &naive_s2_dk, 1e-12, "S2_dk_auto_bw");

        // S3: Shift-invariant within-cluster constancy guard (+1e13 constant shift) AND
        // zero-variation refusal on Unrestricted and Cluster schemes.
        let y_s3 = [1.0, 2.0, 3.0, 4.0];
        let x_shifted_vary = Mat::from_fn(4, 1, |i, _| if i % 2 == 0 { 1e13 } else { 1e13 + 1.0 });
        let cl_s3 = vec![0, 0, 1, 1];
        let cfg_s3_cl = RiTestConfig {
            target_col: 0,
            n_reps: 19,
            scheme: RiPermutationScheme::Cluster {
                clusters: cl_s3.clone(),
            },
            ..RiTestConfig::default()
        };
        assert!(matches!(
            ritest_ols(&y_s3, x_shifted_vary.as_ref(), &cfg_s3_cl),
            Err(SoError::InvalidInput(_))
        ));

        let x_const = Mat::from_fn(4, 1, |_, _| 1.0);
        assert!(matches!(
            ritest_ols(
                &y_s3,
                x_const.as_ref(),
                &RiTestConfig {
                    target_col: 0,
                    n_reps: 19,
                    scheme: RiPermutationScheme::Unrestricted,
                    ..RiTestConfig::default()
                }
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            ritest_ols(&y_s3, x_const.as_ref(), &cfg_s3_cl),
            Err(SoError::InvalidInput(_))
        ));

        // S4: Equilibrated e_y_w handles extreme y (~1e300) accurately without overflow, and
        // refuses genuinely unrepresentable coefficient overflow (y ~ 1e308, d ~ 1e-20) instead
        // of silently swallowing inner-product NumericalInstability into 0.0.
        let (y_p, x_p, _, _, _, _, _) = make_panel_fixture();
        let y_big: Vec<f64> = y_p.iter().map(|&v| v * 1e300).collect();
        let cfg_s4 = RiTestConfig {
            target_col: 1,
            n_reps: 29,
            seed: 404,
            stat_kind: RiStatKind::TStat,
            vcov: PanelVcovSpec::HC1,
            store_draws: true,
            ..RiTestConfig::default()
        };
        let r_base_s4 = ritest_ols(&y_p, x_p.as_ref(), &cfg_s4)?;
        let r_big_s4 = ritest_ols(&y_big, x_p.as_ref(), &cfg_s4)?;
        assert!((r_base_s4.observed_stat - r_big_s4.observed_stat).abs() <= 1e-12);
        assert_eq!(r_base_s4.p_value, r_big_s4.p_value);

        let y_huge: Vec<f64> = y_p.iter().map(|&v| v * 1e306).collect();
        let x_tiny_d = Mat::from_fn(x_p.nrows(), x_p.ncols(), |i, j| {
            if j == 1 {
                x_p[(i, j)] * 1e-20
            } else {
                x_p[(i, j)]
            }
        });
        assert!(matches!(
            ritest_ols(
                &y_huge,
                x_tiny_d.as_ref(),
                &RiTestConfig {
                    target_col: 1,
                    n_reps: 19,
                    stat_kind: RiStatKind::Coef,
                    ..RiTestConfig::default()
                }
            ),
            Err(SoError::NumericalInstability(_))
        ));

        Ok(())
    }
}
