//! Semi-parametric Cox Proportional Hazards (`CoxPhModel`), Grambsch–Therneau (1994)
//! proportional hazards assumption testing (`cox_zph_test`), and Andersen–Gill (1982)
//! counting-process time-varying covariate Cox regression (`CoxTimeVarying`).
//!
//! Achieves full parity with R `survival::coxph` / `survival::cox.zph` and `lifelines`:
//! - Exact tie handling via `Efron` (default), `Breslow`, and `Exact` (Kalbfleisch–Prentice /
//!   Cox 1972 conditional logistic likelihood via overflow-free log-space elementary symmetric
//!   polynomial mixture recursion).
//! - Stratification, non-negative case weights, and $L_1$/$L_2$ elastic-net penalization via
//!   exact proximal Newton with cyclic coordinate-descent soft-thresholding.
//! - Classical inverse-information SEs and Lin–Wei (1989) robust / cluster-robust sandwich SEs.
//! - Exact Breslow/Efron baseline cumulative hazards per stratum, Martingale, Deviance, Score,
//!   and unscaled/scaled Schoenfeld residuals.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use so_autodiff::HyperDual;
use so_core::{
    Alternative, CoefficientRow, ColumnView, ConfInt, FitDiagnostics, HypothesisTest,
    MissingPolicy, SoError, SoResult, SummaryTable, TableView, TabularFit, VcovKind, WeightKind,
    Weights, validate_finite_slice, validate_non_negative, validate_positive,
};
use so_formula::{ArithExpr, DualDesignEval, Factor, Formula, FormulaEncoding};
use so_infer::{
    CheckOutcome, Estimate, HypothesisTarget, PredictScale, Rows, SingleIndexDesign,
    SingleIndexPredictor, StageIdentity, UnverifiedAssumption, VerifiedCheck,
};
use so_linalg::{
    EquilibratedCholesky, Mat, MatRef, SymEigSolver, compensated_dot, dot, group_sum_rows_coded,
    inf_norm, invert_symmetric_spd, l2_norm, mat_mul, mat_mul_t, mat_ref_row_major, mat_vec_mul,
    mat_vec_mul_into, mirror_lower_to_upper_in_place, neumaier_sum, validate_finite_mat,
};
use so_special::{digamma, lgamma, logaddexp, trigamma};

use crate::metrics::weighted_concordance_index;
use crate::nonparametric::{KaplanMeier, KmCiMethod};
use crate::utils::{
    SummarySpec, build_summary_table, build_wald_inference, chisq_sf, compute_centered_col_scales,
    exact_pow2_scale, extract_event_column, invert_info_matrix, invert_penalized_cox_fisher,
    quad_form, resolve_col_names, safe_gram_xtx, serde_mat, solve_damped_spd, std_errors_from_vcov,
    symmetrize, validate_alpha, validate_and_factor_cox_fisher, validate_design_survival,
    vcov_is_full_rank,
};

/// Explicit default missing-value policy for survival regression configs (`MissingPolicy::Raise`).
pub(crate) const fn default_survival_missing() -> MissingPolicy {
    MissingPolicy::Raise
}

/// Validated, prepared observation weights and sample counts following ADR-005.
pub(crate) struct PreparedWeights {
    /// Working weights of length `n` (`0.0` for inactive rows):
    /// - `Uniform`: `1.0`
    /// - `Frequency`: exact unscaled integer replication counts
    /// - `Analytic` / `Sampling`: power-of-two equilibrated and normalized to mean 1 over active rows
    pub(crate) values: Vec<f64>,
    pub(crate) kind: WeightKind,
    pub(crate) n_active: usize,
    pub(crate) n_eff: f64,
}

/// Validate and prepare typed observation weights of length `n` according to ADR-005.
///
/// Equilibrates `Analytic` and `Sampling` active weights via exact power-of-two scaling
/// ([`Weights::equilibrated_active`]) and normalizes active weights to unit average
/// (`w_norm = w_eq * (n_active / sum(w_eq))`), achieving both 0-ULP dyadic invariance
/// (`w -> 8 * w`) and full positive-scale invariance (`w -> 7.5 * w`, `w -> 1e120 * w`).
pub(crate) fn prepare_typed_weights(weights: &Weights, n: usize) -> SoResult<PreparedWeights> {
    weights.validate_len(n)?;
    let kind = weights.kind();
    let n_active = weights.n_active(n);
    let n_eff = weights.n_eff(n)?;
    let values = match weights {
        Weights::Uniform => vec![1.0_f64; n],
        Weights::Frequency(raw) => raw
            .iter()
            .map(|&v| if v == 0.0 { 0.0 } else { v })
            .collect(),
        Weights::Analytic(raw) | Weights::Sampling(raw) => {
            let eq_active = weights.equilibrated_active(n)?;
            let eq_sum = neumaier_sum(&eq_active)?;
            if !eq_sum.is_finite() || eq_sum <= 0.0 {
                return Err(SoError::NumericalInstability(
                    "equilibrated active weight sum became non-finite or non-positive".to_owned(),
                ));
            }
            let scale = (n_active as f64) / eq_sum;
            let mut out = vec![0.0_f64; n];
            let mut eq_iter = eq_active.into_iter();
            for (dst, &raw_w) in out.iter_mut().zip(raw.iter()) {
                if raw_w > 0.0 {
                    let w_eq = eq_iter.next().unwrap_or(0.0);
                    let wn = w_eq * scale;
                    if !wn.is_finite() || wn <= 0.0 {
                        return Err(SoError::NumericalInstability(
                            "normalized active weight underflowed or overflowed finite range"
                                .to_owned(),
                        ));
                    }
                    *dst = wn;
                }
            }
            out
        }
    };
    Ok(PreparedWeights {
        values,
        kind,
        n_active,
        n_eff,
    })
}

/// Maximum tied frequency event count $M_t$ evaluated via direct loop before switching
/// to exact $O(1)$ `lgamma`/`digamma`/`trigamma` + 3-term Euler–Maclaurin moments.
const EFRON_FREQ_DIRECT_LIMIT: u64 = 1024;

/// Six cancellation-free scalar moments for frequency-weighted Efron tie blocks over $k = 1 \dots M$:
/// - $J_0 = \sum_{k=1}^M \ln(A + \frac{k}{M} B)$
/// - $J_1 = \sum_{k=1}^M (A + \frac{k}{M} B)^{-1}$, $K_1 = \sum_{k=1}^M \frac{k/M}{A + \frac{k}{M} B}$
/// - $J_2 = \sum_{k=1}^M (A + \frac{k}{M} B)^{-2}$, $K_2 = \sum_{k=1}^M \frac{k/M}{(A + \frac{k}{M} B)^2}$,
///   $L_2 = \sum_{k=1}^M \frac{(k/M)^2}{(A + \frac{k}{M} B)^2}$
#[derive(Debug, Clone, Copy)]
pub(crate) struct EfronFreqMoments {
    pub(crate) j0: f64,
    pub(crate) j1: f64,
    pub(crate) k1: f64,
    pub(crate) j2: f64,
    pub(crate) k2: f64,
    pub(crate) l2: f64,
}

/// Stirling remainder $S(x) = \ln\Gamma(x) - \bigl((x - \frac{1}{2})\ln x - x + \frac{1}{2}\ln(2\pi)\bigr)$
/// for $x \ge 10$ (accurate to $< 10^{-16}$).
#[inline]
fn stirling_remainder(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0))))
}

/// Evaluate exact $O(1)$ frequency-weighted Efron moments for $M \ge 1$ unit tied events,
/// $A = S_{\text{after},0} \ge 0$, and $B = D_{0,t} > 0$, accurate to $< 3 \times 10^{-15}$
/// relative error across all $A / B \in [0, \infty)$ and $M \in (1024, 2^{53}]$.
pub(crate) fn efron_freq_moments(a: f64, b: f64, m: u64) -> SoResult<EfronFreqMoments> {
    if !a.is_finite() || !b.is_finite() || a < 0.0 || b <= 0.0 || m == 0 {
        return Err(SoError::NumericalInstability(
            "Cox frequency-Efron risk-set denominator vanished or became non-finite".to_owned(),
        ));
    }
    let mf = m as f64;
    let mom = if a == 0.0 {
        let j0 = if m >= 10 {
            mf * (b.ln() - 1.0)
                + 0.5 * (2.0 * std::f64::consts::PI * mf).ln()
                + stirling_remainder(mf)
        } else {
            mf * (b / mf).ln() + lgamma(mf + 1.0)
        };
        let h_m = digamma(mf + 1.0) - digamma(1.0);
        let j1 = (mf / b) * h_m;
        let k1 = mf / b;
        let j2 = (mf / b) * (mf / b) * (trigamma(1.0) - trigamma(mf + 1.0));
        let k2 = j1 / b;
        let l2 = mf / (b * b);
        EfronFreqMoments {
            j0,
            j1,
            k1,
            j2,
            k2,
            l2,
        }
    } else if a <= b {
        let r = a / b;
        let z = mf * r;
        let z1 = z + 1.0;
        let zm1 = z + mf + 1.0;
        // Cancellation-free evaluation of M*ln(B/M) + lgamma(z + M + 1) - lgamma(z + 1).
        let j0 = if z1 >= 10.0 {
            mf * (b.ln() - 1.0)
                + (z + 0.5) * (mf / z1).ln_1p()
                + mf * (z1 / mf).ln_1p()
                + stirling_remainder(zm1)
                - stirling_remainder(z1)
        } else if zm1 >= 10.0 {
            mf * (b.ln() - 1.0) - z1
                + (z + 0.5) * zm1.ln()
                + mf * (z1 / mf).ln_1p()
                + crate::utils::HALF_LN_2PI
                + stirling_remainder(zm1)
                - lgamma(z1)
        } else {
            mf * (b / mf).ln() + lgamma(zm1) - lgamma(z1)
        };
        let j1 = (mf / b) * (digamma(zm1) - digamma(z1));
        let j2 = (mf / b) * (mf / b) * (trigamma(z1) - trigamma(zm1));
        let k1 = (mf - a * j1) / b;
        let k2 = (j1 - a * j2) / b;
        let l2 = (k1 - a * k2) / b;
        EfronFreqMoments {
            j0,
            j1,
            k1,
            j2,
            k2,
            l2,
        }
    } else {
        // A / B > 1 => u = B / A in (0, 1): 3-term Euler-Maclaurin with ln_1p(u) (O(1/M^5) < 4e-18).
        let u = b / a;
        let opu = 1.0 + u;
        let opu2 = opu * opu;
        let opu3 = opu2 * opu;
        let opu4 = opu2 * opu2;
        let opu5 = opu4 * opu;
        let ln1pu = u.ln_1p();
        let inv_m = 1.0 / mf;
        let inv_m3 = inv_m * inv_m * inv_m;
        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u2 * u2;

        // Cancellation-free integrals on [0, 1] for u < 0.05 via alternating Taylor series.
        let (i0, i_k1, i_k2, i_l2) = if u < 0.05 {
            let mut s0 = 0.0_f64;
            let mut sk1 = 0.0_f64;
            let mut sk2 = 0.0_f64;
            let mut sl2 = 0.0_f64;
            let mut pow_u = 1.0_f64;
            let mut sign = 1.0_f64;
            for k in 0..14_u32 {
                let kf = f64::from(k);
                sk1 += sign * pow_u / (kf + 2.0);
                sk2 += sign * ((kf + 1.0) / (kf + 2.0)) * pow_u;
                sl2 += sign * ((kf + 1.0) / (kf + 3.0)) * pow_u;
                pow_u *= u;
                s0 += sign * pow_u / ((kf + 1.0) * (kf + 2.0));
                sign = -sign;
            }
            (s0, sk1, sk2, sl2)
        } else {
            let g = ln1pu / u;
            let i0_v = (opu * ln1pu - u) / u;
            let ik1_v = (u - ln1pu) / u2;
            let ik2_v = (g - 1.0 / opu) / u;
            let il2_v = (1.0 + 1.0 / opu - 2.0 * g) / u2;
            (i0_v, ik1_v, ik2_v, il2_v)
        };
        let i1 = ln1pu / u;

        let p3 = 3.0 + u * (3.0 + u);
        let p4 = 4.0 + u * (6.0 + u * (4.0 + u));
        let p5 = 5.0 + u * (10.0 + u * (10.0 + u * (5.0 + u)));
        let pk2_4 = 16.0 + u * (30.0 + u * (30.0 + u * (15.0 + 3.0 * u)));
        let pl2_4 = 6.0 + u * (10.0 + u * (10.0 + u * (5.0 + u)));

        let j0 = mf * a.ln() + mf * i0 + 0.5 * ln1pu - (u2 / (12.0 * opu)) * inv_m
            + (u4 * p3 / (360.0 * opu3)) * inv_m3;
        let inv_a = 1.0 / a;
        let inv_a2 = inv_a * inv_a;

        let j1 = inv_a
            * (mf * i1 - 0.5 * u / opu + (u2 * (2.0 + u) / (12.0 * opu2)) * inv_m
                - (u4 * p4 / (120.0 * opu4)) * inv_m3);
        let k1 = inv_a
            * (mf * i_k1 + 0.5 / opu - (u * (2.0 + u) / (12.0 * opu2)) * inv_m
                + (u3 * p4 / (120.0 * opu4)) * inv_m3);
        let j2 = inv_a2
            * (mf / opu - 0.5 * u * (2.0 + u) / opu2 + (u2 * p3 / (6.0 * opu3)) * inv_m
                - (u4 * p5 / (30.0 * opu5)) * inv_m3);
        let k2 = inv_a2
            * (mf * i_k2 + 0.5 / opu2 - (u * (4.0 + u * (3.0 + u)) / (12.0 * opu3)) * inv_m
                + (u3 * pk2_4 / (120.0 * opu5)) * inv_m3);
        let l2 = inv_a2
            * (mf * i_l2 + 0.5 / opu2 + (1.0 / (6.0 * opu3)) * inv_m
                - (u2 * pl2_4 / (60.0 * opu5)) * inv_m3);
        EfronFreqMoments {
            j0,
            j1,
            k1,
            j2,
            k2,
            l2,
        }
    };

    if !mom.j0.is_finite()
        || !mom.j1.is_finite()
        || !mom.k1.is_finite()
        || !mom.j2.is_finite()
        || !mom.k2.is_finite()
        || !mom.l2.is_finite()
    {
        return Err(SoError::NumericalInstability(
            "Cox frequency-Efron O(1) moments overflowed finite range".to_owned(),
        ));
    }
    Ok(mom)
}

/// Compute weighted column means $\bar{x}_j = (\sum_{i \in \mathcal{A}} w_i x_{ij}) / (\sum_{i \in \mathcal{A}} w_i)$
/// strictly over active positive-weight rows (`w_i > 0`) via exact power-of-two weight & column
/// equilibration and exact-replay [`compensated_dot`].
fn weighted_col_means(x: MatRef<'_, f64>, weights: &[f64]) -> SoResult<Vec<f64>> {
    let n = x.nrows();
    let p = x.ncols();
    let mut x_mean = vec![0.0_f64; p];
    if n == 0 || p == 0 {
        return Ok(x_mean);
    }
    let active_idx: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter_map(|(i, &wi)| (wi > 0.0).then_some(i))
        .collect();
    let n_act = active_idx.len();
    if n_act == 0 {
        return Ok(x_mean);
    }
    let w_act: Vec<f64> = active_idx.iter().map(|&i| weights[i]).collect();
    let w_max = inf_norm(&w_act);
    if !w_max.is_finite() || w_max == 0.0 {
        return Ok(x_mean);
    }
    let w_scale = exact_pow2_scale(w_max);
    let w_norm: Vec<f64> = w_act.iter().map(|&wi| wi / w_scale).collect();
    let w_norm_total = neumaier_sum(&w_norm)?;

    let mut col_buf = vec![0.0_f64; n_act];
    for (j, mean_slot) in x_mean.iter_mut().enumerate() {
        for (k, &i) in active_idx.iter().enumerate() {
            col_buf[k] = x[(i, j)];
        }
        let max_x = inf_norm(&col_buf);
        if max_x == 0.0 {
            *mean_slot = 0.0;
            continue;
        }
        let sx = exact_pow2_scale(max_x);
        for v in &mut col_buf {
            *v /= sx;
        }
        let s = match compensated_dot(&w_norm, &col_buf) {
            Ok(v) => v,
            Err(SoError::NumericalInstability(_)) => 0.0,
            Err(e) => return Err(e),
        };
        *mean_slot = (s / w_norm_total) * sx;
    }
    Ok(x_mean)
}

/// Compute exact power-of-two column RMS scales strictly over active (`w_i > 0`) rows so
/// zero-weight dead rows never perturb column equilibration.
fn compute_active_col_scales(
    x_centered_rm: &[f64],
    n: usize,
    p: usize,
    weights: &[f64],
) -> SoResult<Vec<f64>> {
    let active_idx: Vec<usize> = weights
        .iter()
        .enumerate()
        .filter_map(|(i, &wi)| (wi > 0.0).then_some(i))
        .collect();
    if active_idx.len() == n {
        return compute_centered_col_scales(x_centered_rm, n, p, Some(weights));
    }
    let n_act = active_idx.len();
    let mut x_act_rm = Vec::with_capacity(n_act * p);
    let mut w_act = Vec::with_capacity(n_act);
    for &i in &active_idx {
        x_act_rm.extend_from_slice(&x_centered_rm[i * p..(i + 1) * p]);
        w_act.push(weights[i]);
    }
    compute_centered_col_scales(&x_act_rm, n_act, p, Some(&w_act))
}

/// Handling method for tied failure times in Cox partial likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieMethod {
    /// Efron's approximation (default, matching R `survival::coxph` and `lifelines`).
    #[default]
    Efron,
    /// Breslow's approximation.
    Breslow,
    /// Exact Kalbfleisch–Prentice / Cox (1972) discrete conditional logistic partial likelihood
    /// computed via log-space elementary symmetric polynomial recursion (requires uniform weights).
    Exact,
}

/// Time transformation $g(t)$ used by the Grambsch–Therneau (1994) proportional hazards test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ZphTransform {
    /// $g(t) = 1 - \hat{S}_{\mathrm{KM}}(t)$ (default, matching R `survival::cox.zph(transform = "km")`).
    #[default]
    KaplanMeier,
    /// $g(t_k) = \mathrm{rank}(t_k)$ among event times (matching `transform = "rank"`).
    Rank,
    /// $g(t) = t$ (matching `transform = "identity"`).
    Identity,
    /// $g(t) = \ln(t)$ for positive event times (matching `transform = "log"`).
    Log,
}

/// Configuration for [`CoxPhModel`] and [`CoxTimeVarying`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoxConfig {
    /// Tied-event approximation method (default [`TieMethod::Efron`]).
    pub tie_method: TieMethod,
    /// Optional stratum identifiers of length `n` (separate baseline hazards per stratum).
    pub strata: Option<Vec<usize>>,
    /// Typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`; default `Uniform`).
    #[serde(default)]
    pub weights: Weights,
    /// Missing-value policy (`Raise` or `Omit`; explicit default `Raise`, refuses `Propagate`).
    #[serde(default = "default_survival_missing")]
    pub missing: MissingPolicy,
    /// Optional cluster identifiers of length `n` for Lin–Wei cluster-robust sandwich SEs.
    pub clusters: Option<Vec<usize>>,
    /// Total elastic-net penalty strength $\lambda \ge 0$ (default `0.0`).
    pub penalizer: f64,
    /// Elastic-net mixing parameter $\alpha_{\ell_1} \in [0, 1]$ (`0.0` = Ridge, `1.0` = Lasso).
    pub l1_ratio: f64,
    /// Use Lin–Wei (1989) robust sandwich SEs as primary SEs (automatically `true` when `clusters` is set).
    pub robust: bool,
    /// Maximum outer Newton / proximal-Newton iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance on parameter step / score norm (default `1e-9`).
    pub tol: f64,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
    /// Optional covariate column names of length `p`.
    pub col_names: Option<Vec<String>>,
}

impl Default for CoxConfig {
    fn default() -> Self {
        Self {
            tie_method: TieMethod::Efron,
            strata: None,
            weights: Weights::Uniform,
            missing: MissingPolicy::Raise,
            clusters: None,
            penalizer: 0.0,
            l1_ratio: 0.0,
            robust: false,
            max_iter: 100,
            tol: 1e-9,
            alpha: 0.05,
            col_names: None,
        }
    }
}

impl CoxConfig {
    /// Set the tie-handling method.
    #[must_use]
    pub fn with_tie_method(mut self, tie_method: TieMethod) -> Self {
        self.tie_method = tie_method;
        self
    }

    /// Attach stratum identifiers.
    #[must_use]
    pub fn with_strata(mut self, strata: &[usize]) -> Self {
        self.strata = Some(strata.to_vec());
        self
    }

    /// Attach typed observation weights (`Uniform`, `Frequency`, `Analytic`, or `Sampling`).
    #[must_use]
    pub fn with_weights(mut self, weights: Weights) -> Self {
        self.weights = weights;
        self
    }

    /// Set the missing-value policy (`MissingPolicy::Raise` or `MissingPolicy::Omit`).
    #[must_use]
    pub fn with_missing(mut self, missing: MissingPolicy) -> Self {
        self.missing = missing;
        self
    }

    /// Attach cluster identifiers (automatically enables cluster-robust Lin–Wei sandwich SEs).
    #[must_use]
    pub fn with_clusters(mut self, clusters: &[usize]) -> Self {
        self.clusters = Some(clusters.to_vec());
        self.robust = true;
        self
    }

    /// Set elastic-net penalty strength `penalizer >= 0` and `l1_ratio in [0, 1]`.
    #[must_use]
    pub fn with_penalizer(mut self, penalizer: f64, l1_ratio: f64) -> Self {
        self.penalizer = penalizer;
        self.l1_ratio = l1_ratio;
        self
    }

    /// Enable or disable Lin–Wei robust sandwich SEs as primary SEs.
    #[must_use]
    pub fn with_robust(mut self, robust: bool) -> Self {
        self.robust = robust;
        self
    }

    /// Set custom covariate column names.
    #[must_use]
    pub fn with_col_names(mut self, col_names: Vec<String>) -> Self {
        self.col_names = Some(col_names);
        self
    }

    fn validate_aux_lengths(&self, n: usize) -> SoResult<()> {
        if let Some(ref strata) = self.strata
            && strata.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "CoxConfig::strata".to_owned(),
                expected: n,
                actual: strata.len(),
            });
        }
        if let Some(ref clusters) = self.clusters
            && clusters.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "CoxConfig::clusters".to_owned(),
                expected: n,
                actual: clusters.len(),
            });
        }
        if let Some(w_raw) = self.weights.as_slice()
            && w_raw.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "CoxConfig::weights".to_owned(),
                expected: n,
                actual: w_raw.len(),
            });
        }
        Ok(())
    }

    fn validate(&self, n: usize) -> SoResult<()> {
        self.missing.validate_for_estimation("CoxConfig")?;
        validate_alpha(self.alpha)?;
        validate_non_negative("CoxConfig::penalizer", self.penalizer)?;
        if !self.l1_ratio.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "CoxConfig::l1_ratio".to_owned(),
                index: 0,
            });
        }
        if !(0.0..=1.0).contains(&self.l1_ratio) {
            return Err(SoError::InvalidInput(format!(
                "CoxConfig::l1_ratio must lie in [0, 1], got {}",
                self.l1_ratio
            )));
        }
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "CoxConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("CoxConfig::tol", self.tol)?;
        self.validate_aux_lengths(n)?;
        self.weights.validate_len(n)?;
        if self.tie_method == TieMethod::Exact
            && let Some(raw_w) = self.weights.as_slice()
            && raw_w.iter().any(|&wi| wi > 0.0 && wi != 1.0)
        {
            return Err(SoError::UnsupportedOperation(
                "TieMethod::Exact requires uniform unit case weights (all active weights must equal 1.0)"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

/// Per-stratum baseline cumulative hazard curve estimated via Breslow/Efron increments.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StratumBaseline {
    /// Original stratum identifier (`0` for unstratified fits).
    pub stratum_id: usize,
    /// Distinct event times in ascending order.
    pub timeline: Vec<f64>,
    /// Cumulative baseline hazard $\hat{H}_{0,s}(t)$ evaluated at $x = 0$.
    pub cumulative_hazard: Vec<f64>,
    /// Cumulative baseline hazard $\hat{H}_{0,s}^{\mathrm{centered}}(t)$ evaluated at $x = \bar{x}$
    /// (overflow-safe anchor matching R `basehaz(..., centered = TRUE)` and `lifelines`).
    pub centered_cumulative_hazard: Vec<f64>,
    /// Baseline survival $\exp(-\hat{H}_{0,s}(t))$ at $x = 0$.
    pub baseline_survival: Vec<f64>,
}

impl StratumBaseline {
    /// Evaluate the centered baseline cumulative hazard $\hat{H}_{0,s}^{\mathrm{centered}}(t)$
    /// as a right-continuous step function.
    #[must_use]
    pub fn centered_cum_hazard_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            0.0
        } else {
            self.centered_cumulative_hazard[pos - 1]
        }
    }

    /// Evaluate the uncentered baseline cumulative hazard $\hat{H}_{0,s}(t)$ at $x = 0$.
    #[must_use]
    pub fn cum_hazard_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            0.0
        } else {
            self.cumulative_hazard[pos - 1]
        }
    }
}

/// Per-covariate diagnostic row from the Grambsch–Therneau (1994) PH assumption test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZphCovariateRow {
    /// Covariate name.
    pub name: String,
    /// Pearson correlation $\rho$ between transformed event times $g(t_k)$ and scaled Schoenfeld residuals.
    pub rho: f64,
    /// One-degree-of-freedom Grambsch–Therneau $\chi^2$ test statistic.
    pub chisq: f64,
    /// Degrees of freedom (`1.0`).
    pub df: f64,
    /// Upper-tail $\chi^2_1$ p-value.
    pub p_value: f64,
}

/// Result of the Grambsch–Therneau (1994) proportional hazards test (`cox_zph_test`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoxZphResult {
    /// Time transformation applied to event times.
    pub transform: ZphTransform,
    /// Per-covariate non-proportionality tests.
    pub covariates: Vec<ZphCovariateRow>,
    /// Global $p$-df $\chi^2$ test across all covariates simultaneously.
    pub global_test: HypothesisTest,
}

/// Fitted semi-parametric Cox Proportional Hazards model returned by [`CoxPhModel`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoxPhFit {
    /// Estimated log-hazard-ratio coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Hazard ratios $\exp(\hat{\beta}_j)$.
    pub hazard_ratios: Vec<f64>,
    /// Active covariance matrix (`robust_vcov` if `robust` or clustered, else `naive_vcov`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Classical inverse observed information covariance $I(\hat{\beta})^{-1}$.
    #[serde(with = "serde_mat")]
    pub naive_vcov: Mat<f64>,
    /// Lin–Wei (1989) robust (or cluster-robust) sandwich covariance $I^{-1} B I^{-1}$.
    #[serde(with = "serde_mat")]
    pub robust_vcov: Mat<f64>,
    /// Standard errors from the active covariance matrix.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics $\hat{\beta}_j / \widehat{\mathrm{SE}}_j$.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Confidence intervals for $\beta_j$.
    pub conf_int: Vec<ConfInt>,
    /// Confidence intervals for hazard ratios $\exp(\beta_j)$.
    pub hazard_ratio_conf_int: Vec<ConfInt>,
    /// Maximized unpenalized partial log-likelihood $\ell(\hat{\beta})$.
    pub log_partial_likelihood: f64,
    /// Null partial log-likelihood $\ell(0)$.
    pub null_log_partial_likelihood: f64,
    /// Harrell's concordance index evaluated on training data.
    pub concordance: f64,
    /// Global likelihood-ratio test $2(\ell(\hat{\beta}) - \ell(0)) \sim \chi^2_p$.
    pub lr_test: HypothesisTest,
    /// Global Wald test $\hat{\beta}^\top V^{-1} \hat{\beta} \sim \chi^2_p$.
    pub wald_test: HypothesisTest,
    /// Global score (log-rank) test $g(0)^\top I(0)^{-1} g(0) \sim \chi^2_p$.
    pub score_test: HypothesisTest,
    /// Baseline cumulative hazards per stratum.
    pub baseline_hazards: Vec<StratumBaseline>,
    /// Martingale residuals $M_i = \delta_i - \hat{H}_0(t_i) e^{x_i^\top \hat{\beta}}$ (length `n`).
    pub martingale_residuals: Vec<f64>,
    /// Deviance residuals $D_i = \operatorname{sign}(M_i) \sqrt{-2[M_i + \delta_i \ln(\delta_i - M_i)]}$ (length `n`).
    pub deviance_residuals: Vec<f64>,
    /// Score residuals matrix $R^{\mathrm{score}} \in \mathbb{R}^{n \times p}$ (matching R `type = "score"`).
    #[serde(with = "serde_mat")]
    pub score_residuals: Mat<f64>,
    /// Event times corresponding to rows of `schoenfeld_residuals` (chronological order).
    pub schoenfeld_times: Vec<f64>,
    /// Unscaled Schoenfeld residuals matrix $\in \mathbb{R}^{n_{\mathrm{events}} \times p}$.
    #[serde(with = "serde_mat")]
    pub schoenfeld_residuals: Mat<f64>,
    /// Scaled Schoenfeld residuals $\hat{\beta} + d I^{-1} s_k \in \mathbb{R}^{n_{\mathrm{events}} \times p}$.
    #[serde(with = "serde_mat")]
    pub scaled_schoenfeld_residuals: Mat<f64>,
    /// Training weighted covariate mean $\bar{x}$ used for overflow-safe centering.
    pub x_mean: Vec<f64>,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Tie-handling method used.
    pub tie_method: TieMethod,
    /// Whether `vcov` / `std_errors` reflect Lin–Wei robust/clustered sandwich SEs.
    pub robust: bool,
    /// Number of active positive-weight clusters when cluster-robust SEs were requested (`None` if unclustered).
    #[serde(default)]
    pub n_clusters: Option<usize>,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of uncensored events (active event sum under `Frequency`, active event count otherwise).
    pub n_events: usize,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight observation count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective degrees-of-freedom sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Whether the optimizer converged cleanly.
    pub converged: bool,
    /// Number of Newton / proximal-Newton iterations performed.
    pub iterations: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
    /// Fitted formula encoding when constructed via [`CoxPhModel::fit_formula`].
    pub encoding: Option<FormulaEncoding>,
    /// Whether a leading intercept column was stripped when fitting from a formula.
    pub dropped_intercept: bool,
    /// Pooled event-time Kaplan–Meier survival values $1 - \hat{S}_{\mathrm{KM}}(t_k)$ for `cox_zph_test`.
    km_transform_at_events: Vec<f64>,
    /// Per-event active observation weights aligned with `schoenfeld_times` for weighted `cox_zph_test`.
    #[serde(default)]
    schoenfeld_weights: Vec<f64>,
}

/// Semi-parametric Cox Proportional Hazards model namespace.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoxPhModel;

/// Internal per-stratum prepared time-sorted layout for standard right-censored Cox PH.
struct CoxStratumData {
    stratum_id: usize,
    /// Observation indices sorted in **descending** order of duration.
    desc_indices: Vec<usize>,
    /// Slices `(start_pos, end_pos)` in `desc_indices` grouping identical durations in descending order.
    blocks: Vec<(usize, usize)>,
    /// Contiguous centered/equilibrated covariate rows ordered by `desc_indices` (`len * p`).
    x_sorted_rm: Vec<f64>,
    /// Positive case weights ordered by `desc_indices`.
    weights_sorted: Vec<f64>,
    /// Event indicators ordered by `desc_indices`.
    events_sorted: Vec<bool>,
}

/// Prepared centered design matrix and stratum index structure shared across Newton steps.
struct CoxPrepared {
    n: usize,
    p: usize,
    /// Centered (and column-equilibrated when unpenalized) design matrix stored row-major.
    x_centered_rm: Vec<f64>,
    x_mean: Vec<f64>,
    x_mean_orig: Vec<f64>,
    col_scales: Vec<f64>,
    durations: Vec<f64>,
    events: Vec<bool>,
    weights: Vec<f64>,
    weight_kind: WeightKind,
    n_active: usize,
    n_eff: f64,
    active_events: usize,
    strata: Vec<CoxStratumData>,
    tie_method: TieMethod,
}

impl CoxPrepared {
    fn from_inputs(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &CoxConfig,
    ) -> SoResult<Self> {
        validate_design_survival(x, durations, events, false, false)?;
        let n = x.nrows();
        let p = x.ncols();
        config.validate(n)?;

        let prep_w = prepare_typed_weights(&config.weights, n)?;
        let weights = prep_w.values;
        let weight_kind = prep_w.kind;

        let active_event_rows = events
            .iter()
            .zip(weights.iter())
            .filter(|&(&e, &w)| e && w > 0.0)
            .count();
        if active_event_rows == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhModel::fit (active uncensored events)".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let active_events: usize = if weight_kind == WeightKind::Frequency {
            let mut total: u64 = 0;
            for (&e, &w) in events.iter().zip(weights.iter()) {
                if e && w > 0.0 {
                    total = total.saturating_add(w.round() as u64);
                }
            }
            usize::try_from(total).unwrap_or(usize::MAX)
        } else {
            active_event_rows
        };

        let x_mean = weighted_col_means(x, &weights)?;

        let mut x_centered_rm = vec![0.0_f64; n * p];
        if let Some(src) = x.try_as_row_major_slice() {
            for (i, (dst_row, src_row)) in x_centered_rm
                .chunks_exact_mut(p)
                .zip(src.chunks_exact(p))
                .enumerate()
            {
                if weights[i] <= 0.0 {
                    continue;
                }
                for ((dst, &val), &mj) in dst_row.iter_mut().zip(src_row.iter()).zip(x_mean.iter())
                {
                    *dst = val - mj;
                }
            }
        } else {
            for i in 0..n {
                if weights[i] <= 0.0 {
                    continue;
                }
                for (j, &mj) in x_mean.iter().enumerate() {
                    x_centered_rm[i * p + j] = x[(i, j)] - mj;
                }
            }
        }
        let col_scales = if config.penalizer == 0.0 {
            compute_active_col_scales(&x_centered_rm, n, p, &weights)?
        } else {
            vec![1.0_f64; p]
        };
        if config.penalizer == 0.0 && col_scales.iter().any(|&s| s != 1.0) {
            for (i, row) in x_centered_rm.chunks_exact_mut(p).enumerate() {
                if weights[i] <= 0.0 {
                    continue;
                }
                for (dst, &sj) in row.iter_mut().zip(col_scales.iter()) {
                    *dst /= sj;
                }
            }
        }
        let x_mean_eq: Vec<f64> = x_mean
            .iter()
            .zip(col_scales.iter())
            .map(|(&m, &s)| m / s)
            .collect();

        let mut strata_map: BTreeMap<usize, Vec<(f64, usize)>> = BTreeMap::new();
        match config.strata.as_deref() {
            Some(s_ids) => {
                for (i, &sid) in s_ids.iter().enumerate() {
                    if weights[i] > 0.0 {
                        strata_map.entry(sid).or_default().push((durations[i], i));
                    }
                }
            }
            None => {
                let mut pairs = Vec::with_capacity(prep_w.n_active);
                for i in 0..n {
                    if weights[i] > 0.0 {
                        pairs.push((durations[i], i));
                    }
                }
                strata_map.insert(0, pairs);
            }
        }

        let mut strata = Vec::with_capacity(strata_map.len());
        for (stratum_id, mut pairs) in strata_map {
            // Deterministic descending-time sort with original-index tie-breaker (identical to
            // stable sort without merge buffer allocation or indirect duration lookups).
            pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let len = pairs.len();
            let mut desc_indices = Vec::with_capacity(len);
            let mut x_sorted_rm = vec![0.0_f64; len * p];
            let mut weights_sorted = Vec::with_capacity(len);
            let mut events_sorted = Vec::with_capacity(len);
            let mut blocks = Vec::new();

            let mut pos = 0usize;
            while pos < len {
                let t = pairs[pos].0;
                let start = pos;
                while pos < len && pairs[pos].0 == t {
                    let orig_i = pairs[pos].1;
                    desc_indices.push(orig_i);
                    weights_sorted.push(weights[orig_i]);
                    events_sorted.push(events[orig_i]);
                    x_sorted_rm[pos * p..(pos + 1) * p]
                        .copy_from_slice(&x_centered_rm[orig_i * p..(orig_i + 1) * p]);
                    pos += 1;
                }
                blocks.push((start, pos));
            }
            strata.push(CoxStratumData {
                stratum_id,
                desc_indices,
                blocks,
                x_sorted_rm,
                weights_sorted,
                events_sorted,
            });
        }

        Ok(Self {
            n,
            p,
            x_centered_rm,
            x_mean: x_mean_eq,
            x_mean_orig: x_mean,
            col_scales,
            durations: durations.to_vec(),
            events: events.to_vec(),
            weights,
            weight_kind,
            n_active: prep_w.n_active,
            n_eff: prep_w.n_eff,
            active_events,
            strata,
            tie_method: config.tie_method,
        })
    }

    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        let base = i * self.p;
        &self.x_centered_rm[base..(base + self.p)]
    }

    /// Evaluate exact partial log-likelihood, gradient, and observed information matrix $I = -H$.
    fn eval_ll_grad_info(
        &self,
        beta: &[f64],
        need_info: bool,
    ) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let p = self.p;
        let max_stratum_len = self
            .strata
            .iter()
            .map(|s| s.desc_indices.len())
            .max()
            .unwrap_or(0);
        let mut eta_s = vec![0.0_f64; max_stratum_len];

        let mut ll = 0.0_f64;
        let mut grad = vec![0.0_f64; p];
        let mut info_acc = if need_info {
            vec![0.0_f64; p * p]
        } else {
            Vec::new()
        };

        let mut s_after_1 = vec![0.0_f64; p];
        let mut s_after_2 = if need_info {
            vec![0.0_f64; p * p]
        } else {
            Vec::new()
        };
        let mut d_1 = vec![0.0_f64; p];
        let mut d_2 = if need_info {
            vec![0.0_f64; p * p]
        } else {
            Vec::new()
        };
        let mut x_d = vec![0.0_f64; p];
        let mut xbar = vec![0.0_f64; p];

        for stratum in &self.strata {
            let len = stratum.desc_indices.len();
            if len == 0 {
                continue;
            }
            let eta_slice = &mut eta_s[..len];
            let x_s_rm = mat_ref_row_major(&stratum.x_sorted_rm, len, p)?;
            mat_vec_mul_into(x_s_rm, beta, eta_slice)?;

            for &lin in eta_slice.iter() {
                if !lin.is_finite() || lin.abs() > 500.0 {
                    return Err(SoError::NumericalInstability(
                        "Cox linear predictor overflowed safe exp range".to_owned(),
                    ));
                }
            }

            // Online running-maximum shift m_curr = max_{k <= pos} eta_k keeps the active risk-set
            // denominator O(1) at every step (preventing subnormal quantization noise on extreme
            // monotone separation while rescaling only O(log n) times on random orderings).
            let mut m_curr = f64::NEG_INFINITY;
            let mut s_after_0 = 0.0_f64;
            s_after_1.fill(0.0);
            s_after_2.fill(0.0);

            for &(b_start, b_end) in &stratum.blocks {
                let is_single_untied = b_end - b_start == 1
                    && !(self.tie_method == TieMethod::Efron
                        && self.weight_kind == WeightKind::Frequency
                        && stratum.events_sorted[b_start]
                        && stratum.weights_sorted[b_start] > 1.0);
                if is_single_untied {
                    // Untied single-observation block: identical across Breslow, Efron, and Exact.
                    let pos = b_start;
                    let lin = eta_slice[pos];
                    if lin > m_curr {
                        if m_curr.is_finite() {
                            let scale = (m_curr - lin).exp();
                            s_after_0 *= scale;
                            for v in &mut s_after_1 {
                                *v *= scale;
                            }
                            if need_info {
                                for a in 0..p {
                                    let row = &mut s_after_2[a * p..(a + 1) * p];
                                    for v in &mut row[a..p] {
                                        *v *= scale;
                                    }
                                }
                            }
                        }
                        m_curr = lin;
                    }
                    let wi = stratum.weights_sorted[pos];
                    let ei = lin - m_curr;
                    let ri = wi * ei.exp();
                    let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];

                    s_after_0 += ri;
                    if need_info {
                        for a in 0..p {
                            let rxa = ri * xi[a];
                            s_after_1[a] += rxa;
                            let row = &mut s_after_2[a * p..(a + 1) * p];
                            for b in a..p {
                                row[b] += rxa * xi[b];
                            }
                        }
                    } else {
                        for a in 0..p {
                            s_after_1[a] += ri * xi[a];
                        }
                    }

                    if stratum.events_sorted[pos] {
                        let s0 = s_after_0;
                        if s0 <= 0.0 || !s0.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "Cox risk-set denominator vanished".to_owned(),
                            ));
                        }
                        ll += wi * ei - wi * s0.ln();
                        for a in 0..p {
                            let xba = s_after_1[a] / s0;
                            xbar[a] = xba;
                            grad[a] += wi * xi[a] - wi * xba;
                        }
                        if need_info {
                            for a in 0..p {
                                let base = a * p;
                                let xba = xbar[a];
                                let s2_row = &s_after_2[base..base + p];
                                let acc_row = &mut info_acc[base..base + p];
                                for b in a..p {
                                    let v = s2_row[b] / s0 - xba * xbar[b];
                                    acc_row[b] += wi * v;
                                }
                            }
                        }
                    }
                    continue;
                }

                // Tied-time block (`b_end - b_start > 1`): advance running shift across the block
                // so every risk-set term in `0..b_end` has `ei <= 0` and max term is O(1).
                let mut block_max = m_curr;
                for &lin in &eta_slice[b_start..b_end] {
                    if lin > block_max {
                        block_max = lin;
                    }
                }
                if block_max > m_curr {
                    if m_curr.is_finite() {
                        let scale = (m_curr - block_max).exp();
                        s_after_0 *= scale;
                        for v in &mut s_after_1 {
                            *v *= scale;
                        }
                        if need_info {
                            for a in 0..p {
                                let row = &mut s_after_2[a * p..(a + 1) * p];
                                for v in &mut row[a..p] {
                                    *v *= scale;
                                }
                            }
                        }
                    }
                    m_curr = block_max;
                }

                let mut m_ev = 0usize;
                let mut w_ev = 0.0_f64;
                let mut e_d = 0.0_f64;
                let mut d_0 = 0.0_f64;
                d_1.fill(0.0);
                d_2.fill(0.0);
                x_d.fill(0.0);

                for pos in b_start..b_end {
                    let wi = stratum.weights_sorted[pos];
                    let ei = eta_slice[pos] - m_curr;
                    let ri = wi * ei.exp();
                    let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];

                    if stratum.events_sorted[pos] {
                        m_ev += 1;
                        w_ev += wi;
                        e_d += wi * ei;
                        d_0 += ri;
                        if need_info {
                            for a in 0..p {
                                let xia = xi[a];
                                let rxa = ri * xia;
                                x_d[a] += wi * xia;
                                d_1[a] += rxa;
                                let row = &mut d_2[a * p..(a + 1) * p];
                                for b in a..p {
                                    row[b] += rxa * xi[b];
                                }
                            }
                        } else {
                            for a in 0..p {
                                let xia = xi[a];
                                x_d[a] += wi * xia;
                                d_1[a] += ri * xia;
                            }
                        }
                    } else {
                        s_after_0 += ri;
                        if need_info {
                            for a in 0..p {
                                let rxa = ri * xi[a];
                                s_after_1[a] += rxa;
                                let row = &mut s_after_2[a * p..(a + 1) * p];
                                for b in a..p {
                                    row[b] += rxa * xi[b];
                                }
                            }
                        } else {
                            for a in 0..p {
                                s_after_1[a] += ri * xi[a];
                            }
                        }
                    }
                }

                if m_ev > 0 {
                    match self.tie_method {
                        TieMethod::Breslow => {
                            let s0 = s_after_0 + d_0;
                            if s0 <= 0.0 || !s0.is_finite() {
                                return Err(SoError::NumericalInstability(
                                    "Cox Breslow risk-set denominator vanished".to_owned(),
                                ));
                            }
                            ll += e_d - w_ev * s0.ln();
                            for a in 0..p {
                                let xba = (s_after_1[a] + d_1[a]) / s0;
                                xbar[a] = xba;
                                grad[a] += x_d[a] - w_ev * xba;
                            }
                            if need_info {
                                for a in 0..p {
                                    let base = a * p;
                                    let xba = xbar[a];
                                    let s2_row = &s_after_2[base..base + p];
                                    let d2_row = &d_2[base..base + p];
                                    let acc_row = &mut info_acc[base..base + p];
                                    for b in a..p {
                                        let v = (s2_row[b] + d2_row[b]) / s0 - xba * xbar[b];
                                        acc_row[b] += w_ev * v;
                                    }
                                }
                            }
                        }
                        TieMethod::Efron => {
                            ll += e_d;
                            for a in 0..p {
                                grad[a] += x_d[a];
                            }
                            if self.weight_kind == WeightKind::Frequency {
                                let m_freq = w_ev.round() as u64;
                                if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                                    let mf = m_freq as f64;
                                    for l in 0..m_freq {
                                        let rem_frac = ((m_freq - l) as f64) / mf;
                                        let a_l = s_after_0 + rem_frac * d_0;
                                        if a_l <= 0.0 || !a_l.is_finite() {
                                            return Err(SoError::NumericalInstability(
                                                "Cox Efron risk-set denominator vanished"
                                                    .to_owned(),
                                            ));
                                        }
                                        ll -= a_l.ln();
                                        for a in 0..p {
                                            let xba = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                                            xbar[a] = xba;
                                            grad[a] -= xba;
                                        }
                                        if need_info {
                                            for a in 0..p {
                                                let base = a * p;
                                                let xba = xbar[a];
                                                let s2_row = &s_after_2[base..base + p];
                                                let d2_row = &d_2[base..base + p];
                                                let acc_row = &mut info_acc[base..base + p];
                                                for b in a..p {
                                                    let c_ab = s2_row[b] + rem_frac * d2_row[b];
                                                    let v = c_ab / a_l - xba * xbar[b];
                                                    acc_row[b] += v;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let mom = efron_freq_moments(s_after_0, d_0, m_freq)?;
                                    ll -= mom.j0;
                                    for a in 0..p {
                                        grad[a] -= mom.j1 * s_after_1[a] + mom.k1 * d_1[a];
                                    }
                                    if need_info {
                                        for a in 0..p {
                                            let base = a * p;
                                            let s1a = s_after_1[a];
                                            let d1a = d_1[a];
                                            let s2_row = &s_after_2[base..base + p];
                                            let d2_row = &d_2[base..base + p];
                                            let acc_row = &mut info_acc[base..base + p];
                                            for b in a..p {
                                                let term1 = mom.j1 * s2_row[b] + mom.k1 * d2_row[b];
                                                let term2 = mom.j2 * s1a * s_after_1[b]
                                                    + mom.k2 * (s1a * d_1[b] + d1a * s_after_1[b])
                                                    + mom.l2 * d1a * d_1[b];
                                                acc_row[b] += term1 - term2;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let w_bar = w_ev / (m_ev as f64);
                                for l in 0..m_ev {
                                    let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                                    // Cancellation-free sum: s_after + (1 - l/m) * d
                                    let a_l = s_after_0 + rem_frac * d_0;
                                    if a_l <= 0.0 || !a_l.is_finite() {
                                        return Err(SoError::NumericalInstability(
                                            "Cox Efron risk-set denominator vanished".to_owned(),
                                        ));
                                    }
                                    ll -= w_bar * a_l.ln();
                                    for a in 0..p {
                                        let xba = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                                        xbar[a] = xba;
                                        grad[a] -= w_bar * xba;
                                    }
                                    if need_info {
                                        for a in 0..p {
                                            let base = a * p;
                                            let xba = xbar[a];
                                            let s2_row = &s_after_2[base..base + p];
                                            let d2_row = &d_2[base..base + p];
                                            let acc_row = &mut info_acc[base..base + p];
                                            for b in a..p {
                                                let c_ab = s2_row[b] + rem_frac * d2_row[b];
                                                let v = c_ab / a_l - xba * xbar[b];
                                                acc_row[b] += w_bar * v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        TieMethod::Exact => {
                            if m_ev == 1 {
                                let s0 = s_after_0 + d_0;
                                if s0 <= 0.0 || !s0.is_finite() {
                                    return Err(SoError::NumericalInstability(
                                        "Cox Exact risk-set denominator vanished".to_owned(),
                                    ));
                                }
                                ll += e_d - s0.ln();
                                for a in 0..p {
                                    let xba = (s_after_1[a] + d_1[a]) / s0;
                                    xbar[a] = xba;
                                    grad[a] += x_d[a] - xba;
                                }
                                if need_info {
                                    for a in 0..p {
                                        let base = a * p;
                                        let xba = xbar[a];
                                        let s2_row = &s_after_2[base..base + p];
                                        let d2_row = &d_2[base..base + p];
                                        let acc_row = &mut info_acc[base..base + p];
                                        for b in a..p {
                                            let v = (s2_row[b] + d2_row[b]) / s0 - xba * xbar[b];
                                            acc_row[b] += v;
                                        }
                                    }
                                }
                            } else {
                                // Risk set is all sorted stratum positions in 0..b_end.
                                let risk_slice: Vec<usize> = (0..b_end).collect();
                                let (log_ed, mu_d, sig_d) = exact_tie_block_dp(
                                    &stratum.x_sorted_rm,
                                    self.p,
                                    &risk_slice,
                                    eta_slice,
                                    m_curr,
                                    m_ev,
                                    need_info,
                                )?;
                                ll += e_d - log_ed;
                                for a in 0..p {
                                    grad[a] += x_d[a] - mu_d[a];
                                }
                                if need_info {
                                    for a in 0..p {
                                        let base = a * p;
                                        for b in a..p {
                                            info_acc[base + b] += sig_d[(b, a)];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Merge event subjects into s_after for all strictly earlier blocks.
                    s_after_0 += d_0;
                    for a in 0..p {
                        s_after_1[a] += d_1[a];
                        if need_info {
                            let base = a * p;
                            let s2_row = &mut s_after_2[base..base + p];
                            let d2_row = &d_2[base..base + p];
                            for b in a..p {
                                s2_row[b] += d2_row[b];
                            }
                        }
                    }
                }
            }
        }

        let mut info = Mat::<f64>::zeros(p, p);
        if need_info {
            for a in 0..p {
                let base = a * p;
                for b in a..p {
                    info[(b, a)] = info_acc[base + b];
                }
            }
            mirror_lower_to_upper_in_place(info.as_mut())?;
        }

        Ok((ll, grad, info))
    }

    /// Evaluate observed null Fisher information $\hat{I}_{(-g)}(0)$ at $\beta = 0$ excluding
    /// rows marked `excluded[i] == true`, returning `(remaining_events, info_minus_g)`.
    fn eval_null_info_excluding(&self, excluded: &[bool]) -> SoResult<(usize, Mat<f64>)> {
        self.eval_null_info_with_method(excluded, self.tie_method)
    }

    /// Evaluate observed null Fisher information $\hat{I}_{(-g)}(0)$ at $\beta = 0$ using
    /// `tie_method` with per-stratum mean centering on non-excluded rows so between-stratum
    /// shifts cannot introduce catastrophic cancellation.
    fn eval_null_info_with_method(
        &self,
        excluded: &[bool],
        tie_method: TieMethod,
    ) -> SoResult<(usize, Mat<f64>)> {
        let p = self.p;
        let mut info = Mat::<f64>::zeros(p, p);
        let mut rem_events = 0usize;
        let mut s_after_1 = vec![0.0_f64; p];
        let mut s_after_2 = vec![0.0_f64; p * p];
        let mut d_1 = vec![0.0_f64; p];
        let mut d_2 = vec![0.0_f64; p * p];
        let mut xbar = vec![0.0_f64; p];
        let mut x_mean_s = vec![0.0_f64; p];
        let mut xc = vec![0.0_f64; p];

        for stratum in &self.strata {
            let mut w_s = 0.0_f64;
            x_mean_s.fill(0.0);
            for &i in &stratum.desc_indices {
                if excluded[i] {
                    continue;
                }
                let wi = self.weights[i];
                if wi <= 0.0 {
                    continue;
                }
                w_s += wi;
                let xi = self.row(i);
                for a in 0..p {
                    x_mean_s[a] += wi * xi[a];
                }
            }
            if w_s <= 0.0 {
                continue;
            }
            for slot in &mut x_mean_s {
                *slot /= w_s;
            }

            let mut s_after_0 = 0.0_f64;
            s_after_1.fill(0.0);
            s_after_2.fill(0.0);

            for &(b_start, b_end) in &stratum.blocks {
                let block = &stratum.desc_indices[b_start..b_end];
                let mut m_ev = 0usize;
                let mut w_ev = 0.0_f64;
                let mut d_0 = 0.0_f64;
                d_1.fill(0.0);
                d_2.fill(0.0);

                for &i in block {
                    if excluded[i] {
                        continue;
                    }
                    let wi = self.weights[i];
                    if wi <= 0.0 {
                        continue;
                    }
                    let xi = self.row(i);
                    for a in 0..p {
                        xc[a] = xi[a] - x_mean_s[a];
                    }
                    if self.events[i] {
                        m_ev += 1;
                        w_ev += wi;
                        d_0 += wi;
                        for a in 0..p {
                            let xia = xc[a];
                            d_1[a] += wi * xia;
                            let base = a * p;
                            for b in a..p {
                                d_2[base + b] += wi * xia * xc[b];
                            }
                        }
                    } else {
                        s_after_0 += wi;
                        for a in 0..p {
                            let xia = xc[a];
                            s_after_1[a] += wi * xia;
                            let base = a * p;
                            for b in a..p {
                                s_after_2[base + b] += wi * xia * xc[b];
                            }
                        }
                    }
                }

                if m_ev > 0 {
                    rem_events += m_ev;
                    match tie_method {
                        TieMethod::Breslow | TieMethod::Exact => {
                            let s0 = s_after_0 + d_0;
                            if s0 > 0.0 && s0.is_finite() {
                                for a in 0..p {
                                    xbar[a] = (s_after_1[a] + d_1[a]) / s0;
                                }
                                for a in 0..p {
                                    let base = a * p;
                                    for b in a..p {
                                        let v = (s_after_2[base + b] + d_2[base + b]) / s0
                                            - xbar[a] * xbar[b];
                                        info[(b, a)] += w_ev * v;
                                    }
                                }
                            }
                        }
                        TieMethod::Efron => {
                            if self.weight_kind == WeightKind::Frequency {
                                let m_freq = w_ev.round() as u64;
                                if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                                    let mf = m_freq as f64;
                                    for l in 0..m_freq {
                                        let rem_frac = ((m_freq - l) as f64) / mf;
                                        let a_l = s_after_0 + rem_frac * d_0;
                                        if a_l > 0.0 && a_l.is_finite() {
                                            for a in 0..p {
                                                xbar[a] = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                                            }
                                            for a in 0..p {
                                                let base = a * p;
                                                for b in a..p {
                                                    let c_ab = s_after_2[base + b]
                                                        + rem_frac * d_2[base + b];
                                                    let v = c_ab / a_l - xbar[a] * xbar[b];
                                                    info[(b, a)] += v;
                                                }
                                            }
                                        }
                                    }
                                } else if d_0 > 0.0 {
                                    let mom = efron_freq_moments(s_after_0, d_0, m_freq)?;
                                    for a in 0..p {
                                        let base = a * p;
                                        let s1a = s_after_1[a];
                                        let d1a = d_1[a];
                                        for b in a..p {
                                            let term1 = mom.j1 * s_after_2[base + b]
                                                + mom.k1 * d_2[base + b];
                                            let term2 = mom.j2 * s1a * s_after_1[b]
                                                + mom.k2 * (s1a * d_1[b] + d1a * s_after_1[b])
                                                + mom.l2 * d1a * d_1[b];
                                            info[(b, a)] += term1 - term2;
                                        }
                                    }
                                }
                            } else {
                                let w_bar = w_ev / (m_ev as f64);
                                for l in 0..m_ev {
                                    let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                                    let a_l = s_after_0 + rem_frac * d_0;
                                    if a_l > 0.0 && a_l.is_finite() {
                                        for a in 0..p {
                                            xbar[a] = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                                        }
                                        for a in 0..p {
                                            let base = a * p;
                                            for b in a..p {
                                                let c_ab =
                                                    s_after_2[base + b] + rem_frac * d_2[base + b];
                                                let v = c_ab / a_l - xbar[a] * xbar[b];
                                                info[(b, a)] += w_bar * v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    s_after_0 += d_0;
                    for a in 0..p {
                        s_after_1[a] += d_1[a];
                        let base = a * p;
                        for b in a..p {
                            s_after_2[base + b] += d_2[base + b];
                        }
                    }
                }
            }
        }

        mirror_lower_to_upper_in_place(info.as_mut())?;
        Ok((rem_events, info))
    }

    /// Compute the exact 1-pass prefix-sum Breslow generalized cluster-leverage upper bound
    /// $B_g$ satisfying $1 - u^\top \hat{I}_{\text{Breslow},(-g)}(0) u / u^\top \hat{I}_{\text{Breslow}}(0) u \le B_g$
    /// for all $u \ne 0$ and $\sum_{g=0}^{G-1} B_g \le 4 p$ in $O(n \log n + n p^2)$ time.
    fn compute_breslow_cluster_bounds(
        &self,
        row_local_cl: &[Option<usize>],
        g_active: usize,
        info_breslow: MatRef<'_, f64>,
        context: &str,
    ) -> SoResult<Vec<f64>> {
        let p = self.p;
        let z_rm = whiten_rows_with_eq_chol(
            &self.x_centered_rm,
            &self.weights,
            self.n,
            p,
            info_breslow,
            context,
        )?;

        let mut bounds = vec![0.0_f64; g_active];
        let mut cl_w = vec![0.0_f64; g_active];
        let mut s1_z = vec![0.0_f64; p];
        let mut d1_z = vec![0.0_f64; p];
        let mut zbar = vec![0.0_f64; p];
        let mut z_mean_s = vec![0.0_f64; p];
        let mut zc = vec![0.0_f64; p];

        for stratum in &self.strata {
            let mut w_s = 0.0_f64;
            z_mean_s.fill(0.0);
            for &i in &stratum.desc_indices {
                let wi = self.weights[i];
                if wi <= 0.0 {
                    continue;
                }
                w_s += wi;
                let zi = &z_rm[i * p..(i + 1) * p];
                for a in 0..p {
                    z_mean_s[a] += wi * zi[a];
                }
            }
            if w_s <= 0.0 {
                continue;
            }
            for slot in &mut z_mean_s {
                *slot /= w_s;
            }

            let mut s_after_0 = 0.0_f64;
            let mut s_after_2_tr = 0.0_f64;
            s1_z.fill(0.0);
            cl_w.fill(0.0);
            let mut max_cl_w = 0.0_f64;
            let mut max_cl_g = 0usize;

            let mut ev_meta_desc: Vec<(f64, f64, Vec<f64>, f64)> = Vec::new();

            for &(b_start, b_end) in &stratum.blocks {
                let block = &stratum.desc_indices[b_start..b_end];
                let mut m_ev = 0usize;
                let mut w_ev = 0.0_f64;
                let mut d0 = 0.0_f64;
                let mut d2_tr = 0.0_f64;
                d1_z.fill(0.0);

                for &i in block {
                    let wi = self.weights[i];
                    if wi <= 0.0 {
                        continue;
                    }
                    if let Some(g) = row_local_cl[i] {
                        cl_w[g] += wi;
                        if cl_w[g] > max_cl_w {
                            max_cl_w = cl_w[g];
                            max_cl_g = g;
                        }
                    }
                    let zi = &z_rm[i * p..(i + 1) * p];
                    let mut z2 = 0.0_f64;
                    for a in 0..p {
                        let za = zi[a] - z_mean_s[a];
                        zc[a] = za;
                        z2 += za * za;
                    }
                    if self.events[i] {
                        m_ev += 1;
                        w_ev += wi;
                        d0 += wi;
                        d2_tr += wi * z2;
                        for a in 0..p {
                            d1_z[a] += wi * zc[a];
                        }
                    } else {
                        s_after_0 += wi;
                        s_after_2_tr += wi * z2;
                        for a in 0..p {
                            s1_z[a] += wi * zc[a];
                        }
                    }
                }

                if m_ev > 0 {
                    let s0 = s_after_0 + d0;
                    if s0 > 0.0 && s0.is_finite() {
                        let alpha_st = w_ev / s0;
                        let mut zbar_norm2 = 0.0_f64;
                        for a in 0..p {
                            let zb = (s1_z[a] + d1_z[a]) / s0;
                            zbar[a] = zb;
                            zbar_norm2 += zb * zb;
                        }
                        let s2_tr = s_after_2_tr + d2_tr;
                        let tau_st = (alpha_st * (s2_tr - s0 * zbar_norm2)).max(0.0);
                        let g_star = (max_cl_w > 0.5 * s0).then_some(max_cl_g);
                        if let Some(gs) = g_star {
                            bounds[gs] += tau_st;
                        }
                        for &i in block {
                            let wi = self.weights[i];
                            if self.events[i]
                                && wi > 0.0
                                && let Some(gi) = row_local_cl[i]
                                && g_star != Some(gi)
                            {
                                bounds[gi] += (wi / w_ev) * tau_st;
                            }
                        }
                        ev_meta_desc.push((
                            self.durations[block[0]],
                            alpha_st,
                            zbar.clone(),
                            alpha_st * zbar_norm2,
                        ));
                    }

                    s_after_0 += d0;
                    s_after_2_tr += d2_tr;
                    for a in 0..p {
                        s1_z[a] += d1_z[a];
                    }
                }
            }

            if ev_meta_desc.is_empty() {
                continue;
            }
            ev_meta_desc.reverse();
            let k_ev = ev_meta_desc.len();
            let mut ev_times = Vec::with_capacity(k_ev);
            let mut pref_a = vec![0.0_f64; k_ev + 1];
            let mut pref_az = vec![0.0_f64; (k_ev + 1) * p];
            let mut pref_az2 = vec![0.0_f64; k_ev + 1];
            for (k, (t_ev, alpha, zb, az2)) in ev_meta_desc.into_iter().enumerate() {
                ev_times.push(t_ev);
                pref_a[k + 1] = pref_a[k] + alpha;
                pref_az2[k + 1] = pref_az2[k] + az2;
                let prev_base = k * p;
                let next_base = (k + 1) * p;
                for a in 0..p {
                    pref_az[next_base + a] = pref_az[prev_base + a] + alpha * zb[a];
                }
            }

            for &i in &stratum.desc_indices {
                let wi = self.weights[i];
                if wi <= 0.0 {
                    continue;
                }
                let Some(gi) = row_local_cl[i] else {
                    continue;
                };
                let k_hi = ev_times.partition_point(|&t| t <= self.durations[i]);
                if k_hi == 0 {
                    continue;
                }
                let zi = &z_rm[i * p..(i + 1) * p];
                let az_hi = &pref_az[k_hi * p..(k_hi + 1) * p];
                let mut z2 = 0.0_f64;
                let mut dot = 0.0_f64;
                for a in 0..p {
                    let za = zi[a] - z_mean_s[a];
                    z2 += za * za;
                    dot += za * az_hi[a];
                }
                let term = (pref_a[k_hi] * z2 - 2.0 * dot + pref_az2[k_hi]).max(0.0);
                bounds[gi] += 2.0 * wi * term;
            }
        }

        Ok(bounds)
    }
}

/// Overflow-free log-space mixture DP computing $(\ln e_d, \nabla \ln e_d, \nabla^2 \ln e_d)$
/// for the Kalbfleisch–Prentice / Cox (1972) exact tied partial likelihood.
fn exact_tie_block_dp(
    x_centered_rm: &[f64],
    p: usize,
    risk_indices: &[usize],
    eta: &[f64],
    eta_shift: f64,
    d: usize,
    need_info: bool,
) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
    let mut log_z = vec![f64::NEG_INFINITY; d + 1];
    log_z[0] = 0.0;
    let mut mu = vec![vec![0.0_f64; p]; d + 1];
    let mut sigma: Vec<Mat<f64>> = if need_info {
        (0..=d).map(|_| Mat::<f64>::zeros(p, p)).collect()
    } else {
        Vec::new()
    };
    let mut delta = vec![0.0_f64; p];

    for (processed, &k) in risk_indices.iter().enumerate() {
        let ek = eta[k] - eta_shift;
        let base = k * p;
        let xk = &x_centered_rm[base..(base + p)];
        let m_hi = d.min(processed + 1);

        for m in (1..=m_hi).rev() {
            let log_prev = log_z[m - 1];
            if !log_prev.is_finite() {
                continue;
            }
            let log_cand = ek + log_prev;
            let log_old = log_z[m];

            if !log_old.is_finite() {
                log_z[m] = log_cand;
                for a in 0..p {
                    mu[m][a] = mu[m - 1][a] + xk[a];
                }
                if need_info {
                    for a in 0..p {
                        for b in a..p {
                            sigma[m][(b, a)] = sigma[m - 1][(b, a)];
                        }
                    }
                }
            } else {
                let log_new = logaddexp(log_old, log_cand);
                let q = (log_cand - log_new).exp().clamp(0.0, 1.0);
                let one_minus_q = 1.0 - q;
                for a in 0..p {
                    delta[a] = (mu[m - 1][a] + xk[a]) - mu[m][a];
                }
                if need_info {
                    let q_omq = q * one_minus_q;
                    for a in 0..p {
                        for b in a..p {
                            let s_old = sigma[m][(b, a)];
                            let s_prev = sigma[m - 1][(b, a)];
                            sigma[m][(b, a)] =
                                one_minus_q * s_old + q * s_prev + q_omq * delta[a] * delta[b];
                        }
                    }
                }
                for a in 0..p {
                    mu[m][a] += q * delta[a];
                }
                log_z[m] = log_new;
            }
        }
    }

    let sig_d = if need_info {
        let mut mat = sigma[d].clone();
        mirror_lower_to_upper_in_place(mat.as_mut())?;
        mat
    } else {
        Mat::<f64>::zeros(p, p)
    };

    Ok((log_z[d], mu[d].clone(), sig_d))
}

/// Solve the convex quadratic Lasso subproblem
/// $\min_u \frac{1}{2} (u - \beta)^\top H (u - \beta) - g^\top (u - \beta) + \lambda_1 \|u\|_1$
/// via cyclic coordinate descent with exact soft-thresholding.
fn solve_proximal_newton_subproblem(
    beta: &[f64],
    grad_smooth: &[f64],
    hess_smooth: MatRef<'_, f64>,
    lambda1: f64,
) -> SoResult<Vec<f64>> {
    let p = beta.len();
    let hb = mat_vec_mul(hess_smooth, beta)?;
    let rhs: Vec<f64> = hb
        .iter()
        .zip(grad_smooth.iter())
        .map(|(&hbi, &gi)| hbi + gi)
        .collect();

    let mut u = beta.to_vec();
    let max_sweeps = (200 * p).max(200);
    for _ in 0..max_sweeps {
        let mut max_change = 0.0_f64;
        for j in 0..p {
            let h_jj = hess_smooth[(j, j)].max(1e-12);
            let mut r_j = rhs[j];
            for (k, &uk) in u.iter().enumerate() {
                if k != j && uk != 0.0 {
                    r_j -= hess_smooth[(j, k)] * uk;
                }
            }
            let u_new = if r_j > lambda1 {
                (r_j - lambda1) / h_jj
            } else if r_j < -lambda1 {
                (r_j + lambda1) / h_jj
            } else {
                0.0
            };
            max_change = max_change.max((u_new - u[j]).abs());
            u[j] = u_new;
        }
        if max_change <= 1e-12 {
            break;
        }
    }
    Ok(u)
}

/// Generic penalized Newton / proximal-Newton ascent driver shared by `CoxPhModel`,
/// `CoxTimeVarying`, and `FineGrayModel`.
pub(crate) struct NewtonResult {
    pub(crate) beta: Vec<f64>,
    pub(crate) ll_unpen: f64,
    pub(crate) ll_null: f64,
    pub(crate) grad_null: Vec<f64>,
    pub(crate) info_null: Mat<f64>,
    pub(crate) info_final: Mat<f64>,
    pub(crate) converged: bool,
    pub(crate) iterations: usize,
}

pub(crate) fn run_penalized_newton<F>(
    p: usize,
    penalizer: f64,
    l1_ratio: f64,
    max_iter: usize,
    tol: f64,
    eval: F,
) -> SoResult<NewtonResult>
where
    F: Fn(&[f64], bool) -> SoResult<(f64, Vec<f64>, Mat<f64>)>,
{
    let lambda2 = penalizer * (1.0 - l1_ratio);
    let lambda1 = penalizer * l1_ratio;

    let mut beta = vec![0.0_f64; p];
    let (ll_null, grad_null, info_null) = eval(&beta, true)?;

    let pen_penalty = |b: &[f64]| -> f64 {
        let nrm = l2_norm(b);
        let l2 = nrm * nrm;
        let l1: f64 = b.iter().map(|&v| v.abs()).sum();
        0.5 * lambda2 * l2 + lambda1 * l1
    };

    let mut ll_curr = ll_null;
    let mut obj_curr = ll_curr - pen_penalty(&beta);
    let mut grad = grad_null.clone();
    let mut info = info_null.clone();

    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..max_iter {
        // Add ridge penalty contribution to smooth gradient and information.
        let mut g_smooth = grad.clone();
        let mut h_smooth = info.clone();
        if lambda2 > 0.0 {
            for j in 0..p {
                g_smooth[j] -= lambda2 * beta[j];
                h_smooth[(j, j)] += lambda2;
            }
        }

        let step_dir = if lambda1 > 0.0 {
            let u = solve_proximal_newton_subproblem(&beta, &g_smooth, h_smooth.as_ref(), lambda1)?;
            u.iter()
                .zip(beta.iter())
                .map(|(&uj, &bj)| uj - bj)
                .collect()
        } else {
            solve_damped_spd(h_smooth.as_ref(), &g_smooth)?
        };

        let step_norm = inf_norm(&step_dir);
        let grad_norm = if lambda1 > 0.0 {
            step_norm
        } else {
            inf_norm(&g_smooth)
        };

        if step_norm <= tol && grad_norm <= tol * 1e2 {
            converged = true;
            iterations = iter;
            break;
        }
        iterations = iter + 1;

        // Safeguarded step-halving line search preventing exp(eta) overflow and ensuring ascent.
        let mut alpha_step = if step_norm > 10.0 {
            10.0 / step_norm
        } else {
            1.0
        };

        let mut accepted = false;
        let mut beta_next = vec![0.0_f64; p];
        for _ in 0..40 {
            for j in 0..p {
                beta_next[j] = beta[j] + alpha_step * step_dir[j];
            }
            if let Ok((ll_try, g_try, info_try)) = eval(&beta_next, true) {
                let obj_try = ll_try - pen_penalty(&beta_next);
                if obj_try.is_finite() && obj_try >= obj_curr - 1e-12 * (1.0 + obj_curr.abs()) {
                    let obj_diff = (obj_try - obj_curr).abs();
                    beta.copy_from_slice(&beta_next);
                    ll_curr = ll_try;
                    obj_curr = obj_try;
                    grad = g_try;
                    info = info_try;
                    accepted = true;
                    if (alpha_step * step_norm) <= tol && obj_diff <= tol * (1.0 + obj_curr.abs()) {
                        converged = true;
                    }
                    break;
                }
            }
            alpha_step *= 0.5;
        }

        if !accepted {
            // Try a tiny gradient-ascent nudge before declaring stagnation.
            converged = grad_norm <= tol * 1e3;
            break;
        }
        if converged {
            break;
        }
    }

    if lambda2 > 0.0 {
        for j in 0..p {
            info[(j, j)] += lambda2;
        }
    }

    Ok(NewtonResult {
        beta,
        ll_unpen: ll_curr,
        ll_null,
        grad_null,
        info_null,
        info_final: info,
        converged,
        iterations,
    })
}

/// Residuals and baseline hazards produced in a single post-fit sweep.
struct CoxPostFit {
    baselines: Vec<StratumBaseline>,
    martingale: Vec<f64>,
    deviance: Vec<f64>,
    score_res: Mat<f64>,
    schoenfeld_times: Vec<f64>,
    schoenfeld_weights: Vec<f64>,
    schoenfeld_res: Mat<f64>,
    eta: Vec<f64>,
}

impl CoxPostFit {
    /// Scale all Schoenfeld residuals in one batch: β + d I⁻¹ sₖ, where `d_events` is the
    /// effective event count ($N_{\text{events}}$ under `Frequency`, active event count otherwise).
    fn scaled_schoenfeld(
        &self,
        beta: &[f64],
        naive_vcov: MatRef<'_, f64>,
        d_events: f64,
    ) -> SoResult<Mat<f64>> {
        let mut scaled = mat_mul_t(self.schoenfeld_res.as_ref(), naive_vcov)?;
        let events = scaled.nrows();
        for (j, &bj) in beta.iter().enumerate() {
            for k in 0..events {
                let value = bj + d_events * scaled[(k, j)];
                if !value.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "Cox: scaled Schoenfeld residual at event {k}, column {j} overflowed"
                    )));
                }
                scaled[(k, j)] = value;
            }
        }
        Ok(scaled)
    }
}

/// Compute exact baseline cumulative hazards per stratum, Martingale, Deviance, Score (O(np)),
/// and unscaled Schoenfeld residuals using flat contiguous buffers (zero per-block heap allocations).
fn compute_cox_postfit(prep: &CoxPrepared, beta: &[f64]) -> SoResult<CoxPostFit> {
    let n = prep.n;
    let p = prep.p;

    let mean_linpred = dot(&prep.x_mean, beta)?;
    let uncenter_scale = (-mean_linpred).exp();

    let mut baselines = Vec::with_capacity(prep.strata.len());
    let mut martingale = vec![0.0_f64; n];
    let mut deviance = vec![0.0_f64; n];
    let mut score_res = Mat::<f64>::zeros(n, p);
    let mut eta_orig = vec![0.0_f64; n];

    let total_active_events: usize = prep
        .strata
        .iter()
        .map(|s| s.events_sorted.iter().filter(|&&e| e).count())
        .sum();
    let single_stratum = prep.strata.len() == 1;
    let mut direct_sch_times = if single_stratum {
        Vec::with_capacity(total_active_events)
    } else {
        Vec::new()
    };
    let mut direct_sch_weights = if single_stratum {
        Vec::with_capacity(total_active_events)
    } else {
        Vec::new()
    };
    let mut direct_sch_res = if single_stratum {
        Mat::<f64>::zeros(total_active_events, p)
    } else {
        Mat::<f64>::zeros(0, 0)
    };
    let mut multi_sch_times = if single_stratum {
        Vec::new()
    } else {
        Vec::with_capacity(total_active_events)
    };
    let mut multi_sch_weights = if single_stratum {
        Vec::new()
    } else {
        Vec::with_capacity(total_active_events)
    };
    let mut multi_sch_flat = if single_stratum {
        Vec::new()
    } else {
        Vec::with_capacity(total_active_events * p)
    };

    let max_stratum_len = prep
        .strata
        .iter()
        .map(|s| s.desc_indices.len())
        .max()
        .unwrap_or(0);
    let mut eta_s = vec![0.0_f64; max_stratum_len];
    let mut risk_s = vec![0.0_f64; max_stratum_len];
    let mut s_after_1 = vec![0.0_f64; p];
    let mut d_1 = vec![0.0_f64; p];
    let mut m_cum = vec![0.0_f64; p];
    let mut m_prev = vec![0.0_f64; p];

    struct EventBlockSummary {
        time: f64,
        dh_full: f64,
        dh_ev_self: f64,
        /// Offset into `ev_xbar_flat` (`idx * p .. (idx + 1) * p`).
        xbar_offset: usize,
        /// Optional offset into `efron_tied_flat` storing `[dm_cum(p), dh_ev_self_vec(p)]`
        /// strictly for tied Efron blocks (`m_ev > 1`).
        efron_tied_offset: Option<usize>,
    }

    for stratum in &prep.strata {
        let len = stratum.desc_indices.len();
        if len == 0 {
            baselines.push(StratumBaseline {
                stratum_id: stratum.stratum_id,
                timeline: Vec::new(),
                cumulative_hazard: Vec::new(),
                centered_cumulative_hazard: Vec::new(),
                baseline_survival: Vec::new(),
            });
            continue;
        }

        let eta_slice = &mut eta_s[..len];
        let risk_slice = &mut risk_s[..len];
        let x_s_rm = mat_ref_row_major(&stratum.x_sorted_rm, len, p)?;
        mat_vec_mul_into(x_s_rm, beta, eta_slice)?;
        for pos in 0..len {
            let e = eta_slice[pos];
            eta_orig[stratum.desc_indices[pos]] = e;
            risk_slice[pos] = e.exp();
        }

        let n_blocks = stratum.blocks.len();
        let mut block_ev_idx: Vec<u32> = vec![u32::MAX; n_blocks];
        let mut ev_summaries: Vec<EventBlockSummary> = Vec::new();
        let mut ev_xbar_flat: Vec<f64> = Vec::new();
        let mut efron_tied_flat: Vec<f64> = Vec::new();

        // Descending pass: compute all per-event-block hazard increments and risk-set means
        // into flat contiguous buffers (zero per-block heap allocations).
        let mut s_after_0 = 0.0_f64;
        s_after_1.fill(0.0);

        for (b_idx, &(b_start, b_end)) in stratum.blocks.iter().enumerate() {
            let is_single_untied = b_end - b_start == 1
                && !(prep.tie_method == TieMethod::Efron
                    && prep.weight_kind == WeightKind::Frequency
                    && stratum.events_sorted[b_start]
                    && stratum.weights_sorted[b_start] > 1.0);
            if is_single_untied {
                let pos = b_start;
                let wi = stratum.weights_sorted[pos];
                let ri = wi * risk_slice[pos];
                let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];
                s_after_0 += ri;
                for a in 0..p {
                    s_after_1[a] += ri * xi[a];
                }
                if stratum.events_sorted[pos] {
                    let s0 = s_after_0;
                    let dh_full = wi / s0;
                    let xbar_offset = ev_xbar_flat.len();
                    for &s1 in &s_after_1 {
                        ev_xbar_flat.push(s1 / s0);
                    }
                    block_ev_idx[b_idx] = ev_summaries.len() as u32;
                    ev_summaries.push(EventBlockSummary {
                        time: prep.durations[stratum.desc_indices[pos]],
                        dh_full,
                        dh_ev_self: dh_full,
                        xbar_offset,
                        efron_tied_offset: None,
                    });
                }
                continue;
            }

            let time = prep.durations[stratum.desc_indices[b_start]];
            let mut d_0 = 0.0_f64;
            d_1.fill(0.0);
            let mut w_ev = 0.0_f64;
            let mut m_ev = 0usize;

            for pos in b_start..b_end {
                let wi = stratum.weights_sorted[pos];
                let ri = wi * risk_slice[pos];
                let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];
                if stratum.events_sorted[pos] {
                    m_ev += 1;
                    w_ev += wi;
                    d_0 += ri;
                    for a in 0..p {
                        d_1[a] += ri * xi[a];
                    }
                } else {
                    s_after_0 += ri;
                    for a in 0..p {
                        s_after_1[a] += ri * xi[a];
                    }
                }
            }

            if m_ev > 0 {
                let xbar_offset = ev_xbar_flat.len();
                let is_freq_efron_tied = prep.tie_method == TieMethod::Efron
                    && prep.weight_kind == WeightKind::Frequency
                    && (w_ev.round() as u64) > 1;
                let (dh_full, dh_ev_self, efron_tied_offset) = if is_freq_efron_tied {
                    let m_freq = w_ev.round() as u64;
                    let mf = m_freq as f64;
                    ev_xbar_flat.resize(xbar_offset + p, 0.0);
                    let tied_off = efron_tied_flat.len();
                    efron_tied_flat.resize(tied_off + 2 * p, 0.0);
                    let xbar_dst = &mut ev_xbar_flat[xbar_offset..xbar_offset + p];
                    let (dm_dst, dh_self_vec_dst) =
                        efron_tied_flat[tied_off..tied_off + 2 * p].split_at_mut(p);
                    if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                        let mut dh_f = 0.0_f64;
                        let mut dh_self = 0.0_f64;
                        for l in 0..m_freq {
                            let rem_frac = ((m_freq - l) as f64) / mf;
                            let a_l = s_after_0 + rem_frac * d_0;
                            let dh_l = 1.0 / a_l;
                            dh_f += dh_l;
                            dh_self += rem_frac * dh_l;
                            for a in 0..p {
                                let xba = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                                xbar_dst[a] += xba / mf;
                                dh_self_vec_dst[a] += rem_frac * dh_l * xba;
                                dm_dst[a] += dh_l * xba;
                            }
                        }
                        (dh_f, dh_self, Some(tied_off))
                    } else {
                        let mom = efron_freq_moments(s_after_0, d_0, m_freq)?;
                        for a in 0..p {
                            xbar_dst[a] = (mom.j1 * s_after_1[a] + mom.k1 * d_1[a]) / mf;
                            dm_dst[a] = mom.j2 * s_after_1[a] + mom.k2 * d_1[a];
                            dh_self_vec_dst[a] = mom.k2 * s_after_1[a] + mom.l2 * d_1[a];
                        }
                        (mom.j1, mom.k1, Some(tied_off))
                    }
                } else if prep.tie_method == TieMethod::Efron && m_ev > 1 {
                    let w_bar = w_ev / (m_ev as f64);
                    let mut dh_f = 0.0_f64;
                    let mut dh_self = 0.0_f64;
                    ev_xbar_flat.resize(xbar_offset + p, 0.0);
                    let tied_off = efron_tied_flat.len();
                    efron_tied_flat.resize(tied_off + 2 * p, 0.0);
                    let xbar_dst = &mut ev_xbar_flat[xbar_offset..xbar_offset + p];
                    let (dm_dst, dh_self_vec_dst) =
                        efron_tied_flat[tied_off..tied_off + 2 * p].split_at_mut(p);
                    for l in 0..m_ev {
                        let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                        let a_l = s_after_0 + rem_frac * d_0;
                        let dh_l = w_bar / a_l;
                        dh_f += dh_l;
                        dh_self += rem_frac * dh_l;
                        for a in 0..p {
                            let xba = (s_after_1[a] + rem_frac * d_1[a]) / a_l;
                            xbar_dst[a] += xba / (m_ev as f64);
                            dh_self_vec_dst[a] += rem_frac * dh_l * xba;
                            dm_dst[a] += dh_l * xba;
                        }
                    }
                    (dh_f, dh_self, Some(tied_off))
                } else {
                    let s0 = s_after_0 + d_0;
                    let dh_f = w_ev / s0;
                    for a in 0..p {
                        ev_xbar_flat.push((s_after_1[a] + d_1[a]) / s0);
                    }
                    (dh_f, dh_f, None)
                };

                block_ev_idx[b_idx] = ev_summaries.len() as u32;
                ev_summaries.push(EventBlockSummary {
                    time,
                    dh_full,
                    dh_ev_self,
                    xbar_offset,
                    efron_tied_offset,
                });

                s_after_0 += d_0;
                for a in 0..p {
                    s_after_1[a] += d_1[a];
                }
            }
        }

        // Ascending pass over blocks: accumulate baseline hazard & residuals.
        let n_ev_blocks = ev_summaries.len();
        let mut timeline = Vec::with_capacity(n_ev_blocks);
        let mut centered_cum_h = Vec::with_capacity(n_ev_blocks);
        let mut uncentered_cum_h = Vec::with_capacity(n_ev_blocks);
        let mut baseline_surv = Vec::with_capacity(n_ev_blocks);

        let mut h_cum = 0.0_f64;
        m_cum.fill(0.0);

        for b_idx in (0..n_blocks).rev() {
            let (b_start, b_end) = stratum.blocks[b_idx];
            let ev_idx = block_ev_idx[b_idx];

            if ev_idx == u32::MAX {
                // Censored-only block: no hazard jump, reuse current h_cum and m_cum directly.
                for pos in b_start..b_end {
                    let orig_i = stratum.desc_indices[pos];
                    let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];
                    let risk_i = risk_slice[pos];
                    let mart = -h_cum * risk_i;
                    martingale[orig_i] = mart;
                    deviance[orig_i] = if mart == 0.0 {
                        0.0
                    } else {
                        mart.signum() * (-2.0 * mart).max(0.0).sqrt()
                    };
                    for a in 0..p {
                        score_res[(orig_i, a)] = -risk_i * (h_cum * xi[a] - m_cum[a]);
                    }
                }
                continue;
            }

            let ev = &ev_summaries[ev_idx as usize];
            let xbar_avg = &ev_xbar_flat[ev.xbar_offset..ev.xbar_offset + p];
            let h_prev = h_cum;
            let is_tied_efron = ev.efron_tied_offset.is_some();
            if is_tied_efron {
                m_prev.copy_from_slice(&m_cum);
            }

            if let Some(tied_off) = ev.efron_tied_offset {
                let dm_cum = &efron_tied_flat[tied_off..tied_off + p];
                for a in 0..p {
                    m_cum[a] += dm_cum[a];
                }
            } else {
                let dh_full = ev.dh_full;
                for a in 0..p {
                    m_cum[a] += dh_full * xbar_avg[a];
                }
            }
            h_cum += ev.dh_full;

            timeline.push(ev.time);
            centered_cum_h.push(h_cum);
            let h_unc = h_cum * uncenter_scale;
            uncentered_cum_h.push(h_unc);
            baseline_surv.push((-h_unc).exp().clamp(0.0, 1.0));

            let h_ev_eff = if is_tied_efron {
                h_prev + ev.dh_ev_self
            } else {
                h_cum
            };

            for pos in b_start..b_end {
                let orig_i = stratum.desc_indices[pos];
                let xi = &stratum.x_sorted_rm[pos * p..(pos + 1) * p];
                let risk_i = risk_slice[pos];
                let is_ev = stratum.events_sorted[pos];

                let h_i_eff = if is_ev { h_ev_eff } else { h_cum };
                let delta_i = if is_ev { 1.0 } else { 0.0 };
                let mart = delta_i - h_i_eff * risk_i;
                martingale[orig_i] = mart;

                let dev_arg = if is_ev {
                    let diff = (1.0 - mart).max(1e-300);
                    -2.0 * (mart + diff.ln())
                } else {
                    -2.0 * mart
                };
                deviance[orig_i] = if mart == 0.0 {
                    0.0
                } else {
                    mart.signum() * dev_arg.max(0.0).sqrt()
                };

                if is_ev {
                    let wi = stratum.weights_sorted[pos];
                    if single_stratum {
                        let k = direct_sch_times.len();
                        direct_sch_times.push(ev.time);
                        direct_sch_weights.push(wi);
                        if let Some(tied_off) = ev.efron_tied_offset {
                            let dh_ev_self_vec = &efron_tied_flat[tied_off + p..tied_off + 2 * p];
                            for a in 0..p {
                                let s_a = xi[a] - xbar_avg[a];
                                direct_sch_res[(k, a)] = s_a;
                                let h_term = h_ev_eff * xi[a] - (m_prev[a] + dh_ev_self_vec[a]);
                                score_res[(orig_i, a)] = s_a - risk_i * h_term;
                            }
                        } else {
                            for a in 0..p {
                                let s_a = xi[a] - xbar_avg[a];
                                direct_sch_res[(k, a)] = s_a;
                                let h_term = h_cum * xi[a] - m_cum[a];
                                score_res[(orig_i, a)] = s_a - risk_i * h_term;
                            }
                        }
                    } else {
                        multi_sch_times.push(ev.time);
                        multi_sch_weights.push(wi);
                        if let Some(tied_off) = ev.efron_tied_offset {
                            let dh_ev_self_vec = &efron_tied_flat[tied_off + p..tied_off + 2 * p];
                            for a in 0..p {
                                let s_a = xi[a] - xbar_avg[a];
                                multi_sch_flat.push(s_a);
                                let h_term = h_ev_eff * xi[a] - (m_prev[a] + dh_ev_self_vec[a]);
                                score_res[(orig_i, a)] = s_a - risk_i * h_term;
                            }
                        } else {
                            for a in 0..p {
                                let s_a = xi[a] - xbar_avg[a];
                                multi_sch_flat.push(s_a);
                                let h_term = h_cum * xi[a] - m_cum[a];
                                score_res[(orig_i, a)] = s_a - risk_i * h_term;
                            }
                        }
                    }
                } else {
                    for a in 0..p {
                        score_res[(orig_i, a)] = -risk_i * (h_cum * xi[a] - m_cum[a]);
                    }
                }
            }
        }

        baselines.push(StratumBaseline {
            stratum_id: stratum.stratum_id,
            timeline,
            cumulative_hazard: uncentered_cum_h,
            centered_cumulative_hazard: centered_cum_h,
            baseline_survival: baseline_surv,
        });
    }

    let (schoenfeld_times, schoenfeld_weights, schoenfeld_res) = if single_stratum {
        (direct_sch_times, direct_sch_weights, direct_sch_res)
    } else {
        // Sort Schoenfeld entries chronologically across all strata (stable on tied event times).
        let n_ev = multi_sch_times.len();
        let mut order: Vec<usize> = (0..n_ev).collect();
        order.sort_by(|&a, &b| multi_sch_times[a].total_cmp(&multi_sch_times[b]));
        let mut schoenfeld_times = Vec::with_capacity(n_ev);
        let mut schoenfeld_weights = Vec::with_capacity(n_ev);
        let mut schoenfeld_res = Mat::<f64>::zeros(n_ev, p);
        for (k, &src_k) in order.iter().enumerate() {
            schoenfeld_times.push(multi_sch_times[src_k]);
            schoenfeld_weights.push(multi_sch_weights[src_k]);
            let row = &multi_sch_flat[src_k * p..(src_k + 1) * p];
            for (a, &val) in row.iter().enumerate() {
                schoenfeld_res[(k, a)] = val;
            }
        }
        (schoenfeld_times, schoenfeld_weights, schoenfeld_res)
    };

    Ok(CoxPostFit {
        baselines,
        martingale,
        deviance,
        score_res,
        schoenfeld_times,
        schoenfeld_weights,
        schoenfeld_res,
        eta: eta_orig,
    })
}

/// Count distinct cluster IDs among active positive-weight rows (`w_i > 0.0`).
/// Returns `None` when `clusters` is `None`.
pub(crate) fn count_active_clusters(weights: &[f64], clusters: Option<&[usize]>) -> Option<usize> {
    let cluster_ids = clusters?;
    let mut distinct = BTreeSet::new();
    for (&w, &cid) in weights.iter().zip(cluster_ids.iter()) {
        if w > 0.0 {
            distinct.insert(cid);
        }
    }
    Some(distinct.len())
}

/// Compute Lin–Wei (1989) robust or cluster-robust sandwich covariance $I^{-1} M I^{-1}$:
/// - `Uniform`: unclustered $\sum R_i R_i^\top$, clustered $\sum_g S_g S_g^\top$.
/// - `Analytic` / `Sampling`: unclustered $\sum_{i \in \mathcal{A}} w_i^2 R_i R_i^\top$,
///   clustered $S_g = \sum_{i \in g \cap \mathcal{A}} w_i R_i$.
/// - `Frequency`: unclustered $\sum_{i \in \mathcal{A}} w_i R_{i,\text{unit}} R_{i,\text{unit}}^\top$
///   (linear in $w_i$), clustered $S_g = \sum_{i \in g \cap \mathcal{A}} w_i R_{i,\text{unit}}$.
/// - Clustered paths ignore dead all-zero clusters and require $G_{\text{act}} \ge 2$.
pub(crate) fn compute_lin_wei_vcov(
    inv_info: MatRef<'_, f64>,
    score_res: MatRef<'_, f64>,
    weights: &[f64],
    weight_kind: WeightKind,
    clusters: Option<&[usize]>,
) -> SoResult<Mat<f64>> {
    let n = score_res.nrows();
    let p = score_res.ncols();
    if n == 0 || p == 0 {
        return Ok(Mat::<f64>::zeros(p, p));
    }
    let active: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    let n_act = active.len();
    if n_act == 0 {
        return Err(SoError::InvalidInput(
            "Cox Lin-Wei sandwich requires at least one active positive-weight observation"
                .to_owned(),
        ));
    }
    let all_unit_weights = weight_kind == WeightKind::Uniform
        || (n_act == n && weights.iter().take(n).all(|&w| w == 1.0));
    let meat = match clusters {
        Some(cluster_ids) => {
            let mut id_to_code: BTreeMap<usize, usize> = BTreeMap::new();
            let mut codes = Vec::with_capacity(n_act);
            for &i in &active {
                let cid = cluster_ids[i];
                let next_id = id_to_code.len();
                let code = *id_to_code.entry(cid).or_insert(next_id);
                codes.push(code);
            }
            let g_active = id_to_code.len();
            if g_active < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "Cox Lin-Wei active clusters".to_owned(),
                    required: 2,
                    actual: g_active,
                });
            }
            let grouped = if all_unit_weights {
                group_sum_rows_coded(score_res, &codes, g_active)?
            } else {
                let w_score = Mat::from_fn(n_act, p, |r, a| {
                    let i = active[r];
                    weights[i] * score_res[(i, a)]
                });
                group_sum_rows_coded(w_score.as_ref(), &codes, g_active)?
            };
            safe_gram_xtx(grouped.as_ref())?
        }
        None => {
            if all_unit_weights {
                safe_gram_xtx(score_res)?
            } else if weight_kind == WeightKind::Frequency {
                let w_score = Mat::from_fn(n_act, p, |r, a| {
                    let i = active[r];
                    weights[i].sqrt() * score_res[(i, a)]
                });
                safe_gram_xtx(w_score.as_ref())?
            } else {
                let w_score = Mat::from_fn(n_act, p, |r, a| {
                    let i = active[r];
                    weights[i] * score_res[(i, a)]
                });
                safe_gram_xtx(w_score.as_ref())?
            }
        }
    };

    let tmp = mat_mul(inv_info, meat.as_ref())?;
    let mut vcov = mat_mul(tmp.as_ref(), inv_info)?;
    symmetrize(&mut vcov)?;
    Ok(vcov)
}

/// Validate composable Cox `Estimate` configuration (`Efron` or `Breslow`, unpenalized)
/// and normalize any supplied case weights by an exact power of two for 0-ULP scale invariance.
fn prepare_estimate_cox_config(n: usize, config: &CoxConfig, context: &str) -> SoResult<CoxConfig> {
    if config.tie_method == TieMethod::Exact {
        return Err(SoError::UnsupportedOperation(
            "Cox composable Estimate supports TieMethod::Efron and TieMethod::Breslow; TieMethod::Exact does not admit Lin-Wei score residuals"
                .to_owned(),
        ));
    }
    if !config.penalizer.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "CoxConfig::penalizer".to_owned(),
            index: 0,
        });
    }
    if config.penalizer > 0.0 {
        return Err(SoError::UnsupportedOperation(
            "Cox composable Estimate requires unpenalized partial likelihood (penalizer == 0.0)"
                .to_owned(),
        ));
    }
    if config.weights.kind() == WeightKind::Frequency
        && let Some(raw_w) = config.weights.as_slice()
        && raw_w.iter().any(|&wi| wi > 1.0)
    {
        return Err(SoError::UnsupportedOperation(format!(
            "{context}: composable Estimate requires one sampling unit per row (Weights::Frequency with w_i > 1 is not supported directly on compressed rows)"
        )));
    }
    config.validate(n)?;

    let mut eff = config.clone();
    eff.clusters = None;
    eff.robust = true;
    match &config.weights {
        Weights::Uniform => {}
        Weights::Frequency(w) => {
            eff.weights = Weights::frequency(w.clone())?;
        }
        Weights::Analytic(w) | Weights::Sampling(w) => {
            let eq_active = config.weights.equilibrated_active(n)?;
            let mut w_norm = vec![0.0_f64; n];
            let mut eq_iter = eq_active.into_iter();
            for (i, &wi) in w.iter().enumerate() {
                if wi > 0.0 {
                    let wn = eq_iter.next().unwrap_or(0.0);
                    if !wn.is_finite() || wn <= 0.0 {
                        return Err(SoError::NumericalInstability(format!(
                            "{context}: positive weight at index {i} underflowed or overflowed after power-of-two normalization"
                        )));
                    }
                    w_norm[i] = wn;
                }
            }
            eff.weights = if config.weights.kind() == WeightKind::Sampling {
                Weights::Sampling(w_norm)
            } else {
                Weights::Analytic(w_norm)
            };
        }
    }
    Ok(eff)
}

/// Build standardized `so-infer` `EvidenceReport` disclosures for Cox partial-likelihood leaves.
fn cox_evidence_disclosures(
    model_kind: &str,
    tie_method: TieMethod,
    iterations: usize,
    min_rel_eig: f64,
    n_events: usize,
    n_active: usize,
    n_intervals: Option<usize>,
) -> (Vec<VerifiedCheck>, Vec<UnverifiedAssumption>) {
    let tie_label = match tie_method {
        TieMethod::Efron => "efron",
        TieMethod::Breslow => "breslow",
        TieMethod::Exact => "exact",
    };
    let mut checks = vec![VerifiedCheck {
        code: "cox_partial_likelihood_convergence_and_curvature".to_owned(),
        outcome: CheckOutcome::Passed,
        detail: format!(
            "verified unpenalized {model_kind} ({tie_label} ties) Newton convergence in {iterations} iterations with full-rank null-equilibrated Fisher curvature (min_rel_eig={min_rel_eig:.3e}, events={n_events}, active_units={n_active})"
        ),
    }];
    if let Some(m_int) = n_intervals {
        checks.push(VerifiedCheck {
            code: "cox_counting_process_non_overlapping_episodes".to_owned(),
            outcome: CheckOutcome::Passed,
            detail: format!(
                "verified {m_int} counting-process intervals aggregate cleanly without within-subject risk-set overlap onto {n_active} unique Sample subjects"
            ),
        });
    }
    let assumptions = vec![
        UnverifiedAssumption {
            code: "cox_independent_censoring".to_owned(),
            domain_scope: "survival_censoring".to_owned(),
            statement: "Censoring (and left-truncation entry in counting-process models) is conditionally independent of failure times given covariates (non-informative censoring within strata).".to_owned(),
        },
        UnverifiedAssumption {
            code: "cox_lin_wei_target_interpretation".to_owned(),
            domain_scope: "semiparametric_cox".to_owned(),
            statement: "Under proportional hazards, beta_hat targets the true log-hazard ratio; under model misspecification, Lin-Wei sandwich inference targets the pseudo-true root of the population partial-likelihood score equation.".to_owned(),
        },
    ];
    (checks, assumptions)
}

/// Whiten active covariate rows by solving $L z_i = x_i$ ($\hat{I}_{\text{Breslow}}(0) = L L^\top$)
/// via non-materializing [`EquilibratedCholesky::factor_strict`] without forming $L$ or $L^{-1}$.
fn whiten_rows_with_eq_chol(
    x_centered_rm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    info_breslow: MatRef<'_, f64>,
    context: &str,
) -> SoResult<Vec<f64>> {
    if p == 0 {
        return Ok(Vec::new());
    }
    let eq_chol = EquilibratedCholesky::factor_strict(info_breslow, context)?;
    let mut z_rm = vec![0.0_f64; n * p];
    if p <= 64 {
        for i in 0..n {
            if weights[i] <= 0.0 {
                continue;
            }
            let dst = &mut z_rm[i * p..(i + 1) * p];
            dst.copy_from_slice(&x_centered_rm[i * p..(i + 1) * p]);
            eq_chol.solve_lower_in_place(dst)?;
        }
    } else {
        let active_rows: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
        if !active_rows.is_empty() {
            let rhs = Mat::from_fn(p, active_rows.len(), |a, k| {
                x_centered_rm[active_rows[k] * p + a]
            });
            let z_mat = eq_chol.solve_lower_mat(rhs.as_ref())?;
            for (k, &i) in active_rows.iter().enumerate() {
                for a in 0..p {
                    z_rm[i * p + a] = z_mat[(a, k)];
                }
            }
        }
    }
    if validate_finite_slice("whitened Breslow covariates", &z_rm).is_err() {
        return Err(SoError::NumericalInstability(format!(
            "{context}: non-finite whitening transform of Breslow null Fisher information"
        )));
    }
    Ok(z_rm)
}

/// Reject formula clauses unsupported by [`CoxPhModel`] (LHS response when `~` is present,
/// `offset(...)`, absorbed `| fe`, IV `| (endog ~ z)`, and `random_effects`) rather than
/// silently ignoring them.
fn validate_cox_formula_clauses(formula: &str, parsed: &Formula, caller: &str) -> SoResult<()> {
    if formula.contains('~') && parsed.lhs.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: Cox formulas must be one-sided RHS expressions (`~ x1 + x2` or `x1 + x2`); specify survival time and event via `duration_col` and `event_col`"
        )));
    }
    if !parsed.offsets.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: `offset(...)` formula terms are not supported by CoxPhModel"
        )));
    }
    if !parsed.fe_terms.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: absorbed fixed-effects clauses `| fe` are not supported by CoxPhModel; pass strata via `CoxConfig::strata`"
        )));
    }
    if parsed.iv.is_some() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: IV formula clauses `| (endog ~ z)` are not supported by CoxPhModel"
        )));
    }
    if !parsed.random_effects.is_empty() {
        return Err(SoError::UnsupportedOperation(format!(
            "{caller}: mixed-effects random_effects `( ... | group )` clauses are not supported by CoxPhModel"
        )));
    }
    Ok(())
}

/// Extract numeric duration column from `table` on `kept_rows`, accepting `ColumnView::F64`
/// directly or `ColumnView::I64` strictly within lossless IEEE-754 integer range `|v| <= 2^53`.
pub(crate) fn extract_duration_column_lossless_kept(
    table: &TableView<'_>,
    duration_col: &str,
    kept_rows: &[usize],
    caller: &str,
) -> SoResult<Vec<f64>> {
    const MAX_EXACT_F64_INT: u64 = 1_u64 << 53;
    match table.column(duration_col)? {
        ColumnView::F64(s) => Ok(kept_rows.iter().map(|&r| s[r]).collect()),
        ColumnView::I64(s) => {
            let mut out = Vec::with_capacity(kept_rows.len());
            for &r in kept_rows {
                let v = s[r];
                if v.unsigned_abs() > MAX_EXACT_F64_INT {
                    return Err(SoError::InvalidInput(format!(
                        "{caller}: duration column `{duration_col}` integer value {v} at row {r} exceeds lossless f64 integer range ±2^53"
                    )));
                }
                out.push(v as f64);
            }
            Ok(out)
        }
        other => Err(SoError::InvalidInput(format!(
            "{caller}: duration column `{duration_col}` has type `{}`, expected `f64` or lossless `i64`",
            other.dtype_name()
        ))),
    }
}

/// Extract a boolean event indicator column from `table` restricted to `kept_rows`.
///
/// Accepts `Bool`, `I64` (`0`/`1`), or `F64` (`0.0`/`1.0`) columns. When all rows are kept,
/// delegates directly to [`extract_event_column`].
pub(crate) fn extract_event_column_kept(
    table: &TableView<'_>,
    event_col: &str,
    kept_rows: &[usize],
) -> SoResult<Vec<bool>> {
    if kept_rows.len() == table.nrows() {
        return extract_event_column(table, event_col);
    }
    match table.column(event_col)? {
        ColumnView::Bool(vals) => Ok(kept_rows.iter().map(|&r| vals[r]).collect()),
        ColumnView::I64(vals) => {
            let mut out = Vec::with_capacity(kept_rows.len());
            for &r in kept_rows {
                let v = vals[r];
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(SoError::InvalidInput(format!(
                            "event column `{event_col}`[{r}] must be 0 or 1, got {v}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        ColumnView::F64(vals) => {
            let mut out = Vec::with_capacity(kept_rows.len());
            for &r in kept_rows {
                let v = vals[r];
                if !v.is_finite() {
                    return Err(SoError::NonFiniteInput {
                        name: event_col.to_owned(),
                        index: r,
                    });
                }
                if v == 0.0 {
                    out.push(false);
                } else if v == 1.0 {
                    out.push(true);
                } else {
                    return Err(SoError::InvalidInput(format!(
                        "event column `{event_col}`[{r}] must be 0.0 or 1.0, got {v}"
                    )));
                }
            }
            Ok(out)
        }
        other => Err(SoError::InvalidInput(format!(
            "event column `{event_col}` has unsupported type `{}`; expected bool, i64, or f64",
            other.dtype_name()
        ))),
    }
}

fn collect_arith_expr_vars<'a>(expr: &'a ArithExpr, out: &mut BTreeSet<&'a str>) {
    match expr {
        ArithExpr::Var(v) => {
            out.insert(v.as_str());
        }
        ArithExpr::Literal(_) => {}
        ArithExpr::Unary { expr: inner, .. } => collect_arith_expr_vars(inner, out),
        ArithExpr::Binary { lhs, rhs, .. } => {
            collect_arith_expr_vars(lhs, out);
            collect_arith_expr_vars(rhs, out);
        }
    }
}

fn collect_factor_vars<'a>(factor: &'a Factor, out: &mut BTreeSet<&'a str>) {
    match factor {
        Factor::Var(v)
        | Factor::Categorical { var: v, .. }
        | Factor::Lag { var: v, .. }
        | Factor::Diff { var: v, .. } => {
            out.insert(v.as_str());
        }
        Factor::Dot => {}
        Factor::Indicator(spec) => {
            out.insert(spec.factor_var.as_str());
            if let Some(v) = &spec.interact_var {
                out.insert(v.as_str());
            }
        }
        Factor::SunAb(spec) => {
            out.insert(spec.cohort_var.as_str());
            out.insert(spec.period_var.as_str());
        }
        Factor::Identity(e)
        | Factor::Log(e)
        | Factor::Exp(e)
        | Factor::Sqrt(e)
        | Factor::Abs(e)
        | Factor::Center(e)
        | Factor::Scale(e)
        | Factor::Poly { expr: e, .. }
        | Factor::BSpline { expr: e, .. }
        | Factor::NaturalSpline { expr: e, .. } => collect_arith_expr_vars(e, out),
    }
}

/// Validate lossless numeric `i64` bounds on formula predictors while excluding auxiliary
/// survival table columns (`duration_col`, `event_col`, `unit_col`) from `~ .` wildcard scans
/// (still respecting `~ . - uuid` and `~ . - id + C(id)` via a zero-copy filtered [`TableView`]).
pub(crate) fn validate_formula_lossless_i64_excluding(
    parsed: &Formula,
    table: &TableView<'_>,
    aux_table_cols: &[&str],
    caller: &str,
) -> SoResult<()> {
    if !parsed.contains_dot() {
        return parsed.validate_lossless_numeric_i64(caller, table);
    }
    let mut explicit_vars: BTreeSet<&str> = BTreeSet::new();
    if let Some(ref lhs) = parsed.lhs {
        collect_factor_vars(lhs, &mut explicit_vars);
    }
    for term in &parsed.terms {
        for factor in &term.factors {
            collect_factor_vars(factor, &mut explicit_vars);
        }
    }
    let mut sub_cols: Vec<(&str, ColumnView<'_>)> = Vec::with_capacity(table.ncols());
    for col_name in table.column_names() {
        if aux_table_cols.contains(&col_name) && !explicit_vars.contains(col_name) {
            continue;
        }
        sub_cols.push((col_name, table.column(col_name)?));
    }
    let sub_table = TableView::from_columns(sub_cols)?;
    parsed.validate_lossless_numeric_i64(caller, &sub_table)
}

/// Subset optional row-aligned `CoxConfig` fields (`strata`, `clusters`, `weights`) to `kept_rows`.
fn subset_cox_config(config: &CoxConfig, kept_rows: &[usize], n_raw: usize) -> SoResult<CoxConfig> {
    config.validate_aux_lengths(n_raw)?;
    let mut out = config.clone();
    if let Some(ref strata) = config.strata {
        out.strata = Some(kept_rows.iter().map(|&r| strata[r]).collect());
    }
    if let Some(ref clusters) = config.clusters {
        out.clusters = Some(kept_rows.iter().map(|&r| clusters[r]).collect());
    }
    out.weights = config.weights.select_rows(kept_rows)?;
    out.missing = MissingPolicy::Raise;
    Ok(out)
}

/// Leave-one-cluster-out `CR0` identifiability check for Cox PH and Andersen–Gill models.
///
/// Checks that uncensored events span at least 2 distinct root clusters, computes the proven
/// row-order and cluster-ID invariant 1-pass Breslow generalized cluster-leverage upper bound
/// $B_g$ ($\sum_g B_g \le 4p$, guaranteeing $B_g \ge 1.0 > 0.5$ whenever removing cluster $g$
/// collapses any directional null Breslow/Efron Fisher curvature), and verifies exact
/// $\hat{I}_{(-g)}(0)$ on every candidate cluster $\{g : B_g \ge 0.5\}$ ($\le 8p$ clusters).
#[allow(
    clippy::too_many_arguments,
    reason = "Shared Cox PH and Andersen-Gill LOCO CR0 event-risk identifiability verifier"
)]
fn check_cox_loco_cr0<B, F>(
    active_rows: &Rows,
    row_clusters: &[Option<usize>],
    weights: &[f64],
    events: &[bool],
    info_null: MatRef<'_, f64>,
    context: &str,
    compute_bounds: B,
    mut eval_null_info_without: F,
) -> SoResult<Vec<Option<String>>>
where
    B: FnOnce(&[Option<usize>], usize) -> SoResult<Vec<f64>>,
    F: FnMut(&[bool]) -> SoResult<(usize, Mat<f64>)>,
{
    let p = info_null.nrows();
    let mut restrictions = vec![None; p];
    let Some(code_iter) = active_rows.cluster_codes() else {
        return Ok(restrictions);
    };
    let active_codes: Vec<usize> = code_iter.collect();
    let mut active_uniq: BTreeSet<usize> = BTreeSet::new();
    for &c in &active_codes {
        active_uniq.insert(c);
    }
    if active_uniq.len() < 2 {
        // Fewer than 2 active clusters is already rejected by `so-infer` on CR0 requests.
        return Ok(restrictions);
    }

    // 1. Check uncensored event cluster span.
    let mut ev_clusters: BTreeSet<usize> = BTreeSet::new();
    for (i, &cl_opt) in row_clusters.iter().enumerate() {
        if let Some(cl) = cl_opt
            && weights[i] > 0.0
            && events[i]
        {
            ev_clusters.insert(cl);
        }
    }
    if ev_clusters.len() < 2 {
        let reason = format!(
            "{context}: uncensored events reside in only {} active cluster(s); CR0 requires events across at least 2 clusters",
            ev_clusters.len()
        );
        return Ok(vec![Some(reason); p]);
    }

    // 2. Deterministic dense local cluster mapping across ALL active clusters (including
    //    censored-only risk-set carrier clusters with zero uncensored events).
    let uniq_clusters: Vec<usize> = active_uniq.into_iter().collect();
    let g_active = uniq_clusters.len();
    let mut root_to_local: BTreeMap<usize, usize> = BTreeMap::new();
    for (loc, &root_cl) in uniq_clusters.iter().enumerate() {
        root_to_local.insert(root_cl, loc);
    }
    let n_rows = row_clusters.len();
    let row_local_cl: Vec<Option<usize>> = row_clusters
        .iter()
        .map(|cl_opt| cl_opt.and_then(|c| root_to_local.get(&c).copied()))
        .collect();

    // 3. Universal 1-pass Breslow cluster-leverage bound B_g (sum_g B_g <= 4p).
    let bounds = compute_bounds(&row_local_cl, g_active)?;
    let candidates: Vec<usize> = (0..g_active)
        .filter(|&loc_g| !bounds[loc_g].is_finite() || bounds[loc_g] >= 0.5)
        .map(|loc_g| uniq_clusters[loc_g])
        .collect();

    let d0: Vec<f64> = (0..p).map(|j| info_null[(j, j)].sqrt()).collect();
    let mut excluded = vec![false; n_rows];

    for g in candidates {
        if restrictions.iter().all(Option::is_some) {
            break;
        }
        for (slot, &cl_opt) in excluded.iter_mut().zip(row_clusters.iter()) {
            *slot = cl_opt == Some(g);
        }
        let (rem_events, info_mg) = eval_null_info_without(&excluded)?;
        if rem_events == 0 {
            for slot in &mut restrictions {
                slot.get_or_insert_with(|| {
                    format!(
                        "{context}: removing one cluster leaves zero uncensored events (single-cluster structural dependence)"
                    )
                });
            }
            break;
        }

        let mut need_eig = false;
        for (j, slot) in restrictions.iter_mut().enumerate() {
            if slot.is_some() {
                continue;
            }
            if !info_mg[(j, j)].is_finite() || info_mg[(j, j)] <= 1e-12 * info_null[(j, j)] {
                *slot = Some(format!(
                    "{context}: covariate {j} loses all risk-set information when one cluster is removed (single-cluster structural dependence)"
                ));
            } else {
                need_eig = true;
            }
        }
        if !need_eig {
            continue;
        }

        let mut c_mg = Mat::from_fn(p, p, |a, b| (info_mg[(a, b)] / d0[a]) / d0[b]);
        symmetrize(&mut c_mg)?;
        match SymEigSolver::factor(c_mg.as_ref()) {
            Ok(eig) => {
                let evals = eig.eigenvalues();
                let evecs = eig.eigenvectors();
                let lmax = evals.iter().copied().fold(0.0_f64, f64::max);
                let tol = (p as f64) * 1e-12 * lmax.max(1e-300);
                for (j, slot) in restrictions.iter_mut().enumerate() {
                    if slot.is_some() {
                        continue;
                    }
                    let mut null_sq = 0.0_f64;
                    for (k, &ev) in evals.iter().enumerate() {
                        if ev <= tol {
                            let vjk = evecs[(j, k)];
                            null_sq += vjk * vjk;
                        }
                    }
                    if null_sq.sqrt() >= 1e-6 {
                        *slot = Some(format!(
                            "{context}: covariate {j} is structurally unidentifiable in partial-likelihood risk sets when one cluster is removed"
                        ));
                    }
                }
            }
            Err(_) => {
                for (j, slot) in restrictions.iter_mut().enumerate() {
                    slot.get_or_insert_with(|| {
                        format!(
                            "{context}: leave-one-cluster-out null Fisher matrix could not be certified for covariate {j}"
                        )
                    });
                }
            }
        }
    }

    Ok(restrictions)
}

impl CoxPhModel {
    /// Fit a semi-parametric Cox Proportional Hazards model.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, `MissingPolicy::Propagate`, `±Inf` inputs,
    /// `Weights::Sampling` with `robust == false` and no `clusters`, `TieMethod::Exact` with
    /// non-unit weights, zero active uncensored events, singular information matrix, or numerical
    /// instability.
    pub fn fit(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &CoxConfig,
    ) -> SoResult<CoxPhFit> {
        config.missing.validate_for_estimation("CoxPhModel::fit")?;
        let n_raw = durations.len();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhModel::fit".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if events.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "events".to_owned(),
                expected: n_raw,
                actual: events.len(),
            });
        }
        if x.nrows() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "design matrix rows".to_owned(),
                expected: n_raw,
                actual: x.nrows(),
            });
        }
        let p = x.ncols();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "design matrix must have at least one covariate column".to_owned(),
            ));
        }
        config.validate_aux_lengths(n_raw)?;

        if config.missing == MissingPolicy::Raise {
            return Self::fit_inner(x, durations, events, config, n_raw);
        }

        // MissingPolicy::Omit: unconditionally reject ±Inf across durations, X, and weights,
        // and omit NaN rows listwise.
        let x_cols: Vec<Vec<f64>> = (0..p)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 2);
        scan_cols.push(("durations", durations));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let cfg_sub = subset_cox_config(config, &kept_rows, n_raw)?;
        if kept_rows.len() == n_raw {
            return Self::fit_inner(x, durations, events, &cfg_sub, n_raw);
        }
        let n_ret = kept_rows.len();
        let x_sub = Mat::from_fn(n_ret, p, |r, j| x[(kept_rows[r], j)]);
        let dur_sub: Vec<f64> = kept_rows.iter().map(|&i| durations[i]).collect();
        let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| events[i]).collect();
        Self::fit_inner(x_sub.as_ref(), &dur_sub, &ev_sub, &cfg_sub, n_raw)
    }

    fn fit_inner(
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &CoxConfig,
        n_obs_raw: usize,
    ) -> SoResult<CoxPhFit> {
        let use_robust = config.robust || config.clusters.is_some();
        if config.weights.kind() == WeightKind::Sampling && !use_robust {
            return Err(SoError::InvalidInput(
                "CoxPhModel with Weights::Sampling requires Lin-Wei robust or cluster-robust sandwich SEs (set `robust = true` or supply `clusters`); classical inverse-information SEs are invalid under sampling weights"
                    .to_owned(),
            ));
        }

        let prep = CoxPrepared::from_inputs(x, durations, events, config)?;
        let p = prep.p;
        let col_names = resolve_col_names(p, config.col_names.as_deref())?;

        let newton = run_penalized_newton(
            p,
            config.penalizer,
            config.l1_ratio,
            config.max_iter,
            config.tol,
            |b, need_info| prep.eval_ll_grad_info(b, need_info),
        )?;

        let naive_vcov_eq = invert_penalized_cox_fisher(
            newton.info_null.as_ref(),
            newton.info_final.as_ref(),
            &newton.beta,
            config.penalizer,
            config.l1_ratio,
            "CoxPhModel::fit",
        )?;
        if !newton.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "CoxPhModel Newton-Raphson".to_owned(),
                iterations: newton.iterations,
                detail: format!(
                    "partial likelihood Newton-Raphson failed to converge within {} iterations",
                    config.max_iter
                ),
            });
        }
        let mut post = compute_cox_postfit(&prep, &newton.beta)?;
        let robust_vcov_eq = compute_lin_wei_vcov(
            naive_vcov_eq.as_ref(),
            post.score_res.as_ref(),
            &prep.weights,
            prep.weight_kind,
            config.clusters.as_deref(),
        )?;

        let active_vcov_eq = if use_robust {
            robust_vcov_eq.clone()
        } else {
            naive_vcov_eq.clone()
        };

        // Check separation overflow in scale-equilibrated coordinates (where well-posed models have O(1) beta).
        if config.penalizer == 0.0 {
            let std_errors_eq = std_errors_from_vcov(active_vcov_eq.as_ref());
            let (_, _, conf_int_eq) =
                build_wald_inference(&newton.beta, &std_errors_eq, config.alpha)?;
            for (&b_eq, ci_eq) in newton.beta.iter().zip(conf_int_eq.iter()) {
                if !b_eq.exp().is_finite()
                    || !ci_eq.lower.exp().is_finite()
                    || !ci_eq.upper.exp().is_finite()
                {
                    return Err(SoError::NumericalInstability(
                        "CoxPhModel::fit: equilibrated hazard ratio CI overflowed finite range (monotone likelihood / separation)".to_owned(),
                    ));
                }
            }
        }

        // Unscale equilibrated parameters, covariances, and score/Schoenfeld residuals back to natural x units.
        let s = &prep.col_scales;
        let beta_orig: Vec<f64> = newton
            .beta
            .iter()
            .zip(s.iter())
            .map(|(&b, &sj)| b / sj)
            .collect();
        let mut naive_vcov = Mat::from_fn(p, p, |a, b| (naive_vcov_eq[(a, b)] / s[a]) / s[b]);
        symmetrize(&mut naive_vcov)?;
        let mut robust_vcov = Mat::from_fn(p, p, |a, b| (robust_vcov_eq[(a, b)] / s[a]) / s[b]);
        symmetrize(&mut robust_vcov)?;
        let active_vcov = if use_robust {
            robust_vcov.clone()
        } else {
            naive_vcov.clone()
        };
        for i in 0..prep.n {
            for (j, &sj) in s.iter().enumerate() {
                post.score_res[(i, j)] *= sj;
            }
        }
        let n_sch_rows = post.schoenfeld_times.len();
        for k in 0..n_sch_rows {
            for (j, &sj) in s.iter().enumerate() {
                post.schoenfeld_res[(k, j)] *= sj;
            }
        }

        let std_errors = std_errors_from_vcov(active_vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&beta_orig, &std_errors, config.alpha)?;

        let hazard_ratios: Vec<f64> = beta_orig.iter().map(|&b| b.exp()).collect();
        let hazard_ratio_conf_int: Vec<ConfInt> = conf_int
            .iter()
            .map(|ci| ConfInt {
                lower: ci.lower.exp(),
                upper: ci.upper.exp(),
                level: ci.level,
            })
            .collect();

        // Global LR, Wald, and Score tests (df = p), computed in equilibrated coordinates for scale invariance.
        // Under WeightKind::Sampling, LR and Score chi2_p claims are omitted (pseudo-likelihood).
        let df_p = p as f64;
        let (lr_test, score_test) = if prep.weight_kind == WeightKind::Sampling {
            (
                HypothesisTest {
                    test_name:
                        "Cox PH Pseudo-Likelihood-Ratio (omitted: not chi2-calibrated under sampling weights)"
                            .to_owned(),
                    statistic: f64::NAN,
                    p_value: f64::NAN,
                    df: None,
                    alternative: Alternative::TwoSided,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                },
                HypothesisTest {
                    test_name:
                        "Cox PH Score test (omitted: not chi2-calibrated under sampling weights)"
                            .to_owned(),
                    statistic: f64::NAN,
                    p_value: f64::NAN,
                    df: None,
                    alternative: Alternative::TwoSided,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                },
            )
        } else {
            let lr_stat = (2.0 * (newton.ll_unpen - newton.ll_null)).max(0.0);
            let lr = HypothesisTest {
                test_name: "Cox PH Likelihood-Ratio test".to_owned(),
                statistic: lr_stat,
                p_value: chisq_sf(lr_stat, df_p)?,
                df: Some(df_p),
                alternative: Alternative::TwoSided,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            };
            let score_stat = match invert_info_matrix(newton.info_null.as_ref()) {
                Ok((i0_inv, _)) => quad_form(&newton.grad_null, i0_inv.as_ref())?.max(0.0),
                Err(_) => 0.0,
            };
            let score = HypothesisTest {
                test_name: "Cox PH Score (Log-Rank) test".to_owned(),
                statistic: score_stat,
                p_value: chisq_sf(score_stat, df_p)?,
                df: Some(df_p),
                alternative: Alternative::TwoSided,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            };
            (lr, score)
        };

        let wald_stat = match invert_info_matrix(active_vcov_eq.as_ref()) {
            Ok((v_inv, _)) => quad_form(&newton.beta, v_inv.as_ref())?.max(0.0),
            Err(_) => 0.0,
        };
        let wald_test = HypothesisTest {
            test_name: "Cox PH Wald test".to_owned(),
            statistic: wald_stat,
            p_value: chisq_sf(wald_stat, df_p)?,
            df: Some(df_p),
            alternative: Alternative::TwoSided,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        // Training weighted Harrell concordance index and weighted pooled KM transform strictly
        // on active rows so observation weights are honored and dead rows never leak.
        let neg_eta: Vec<f64> = post.eta.iter().map(|&v| -v).collect();
        let concordance =
            weighted_concordance_index(durations, events, &neg_eta, &prep.weights).unwrap_or(0.5);
        let km_pooled = KaplanMeier::fit_weighted(
            durations,
            events,
            &config.weights,
            MissingPolicy::Raise,
            config.alpha,
            KmCiMethod::LogLog,
        )?;

        let w_ev_total = neumaier_sum(&post.schoenfeld_weights)?;
        let scaled_schoenfeld =
            post.scaled_schoenfeld(&beta_orig, naive_vcov.as_ref(), w_ev_total)?;

        // Precompute pooled KM transform 1 - S_KM(t_k) at sorted event times via O(n) scan.
        let km_timeline = &km_pooled.timeline;
        let km_surv = &km_pooled.survival;
        let mut km_pos = 0usize;
        let mut km_transform_at_events = Vec::with_capacity(post.schoenfeld_times.len());
        for &t in &post.schoenfeld_times {
            while km_pos < km_timeline.len() && km_timeline[km_pos] <= t {
                km_pos += 1;
            }
            let s_val = if km_pos == 0 {
                1.0
            } else {
                km_surv[km_pos - 1]
            };
            km_transform_at_events.push(1.0 - s_val);
        }

        Ok(CoxPhFit {
            coefficients: beta_orig,
            hazard_ratios,
            vcov: active_vcov,
            naive_vcov,
            robust_vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            hazard_ratio_conf_int,
            log_partial_likelihood: newton.ll_unpen,
            null_log_partial_likelihood: newton.ll_null,
            concordance,
            lr_test,
            wald_test,
            score_test,
            baseline_hazards: post.baselines,
            martingale_residuals: post.martingale,
            deviance_residuals: post.deviance,
            score_residuals: post.score_res,
            schoenfeld_times: post.schoenfeld_times,
            schoenfeld_residuals: post.schoenfeld_res,
            scaled_schoenfeld_residuals: scaled_schoenfeld,
            x_mean: prep.x_mean_orig,
            col_names,
            tie_method: config.tie_method,
            robust: use_robust,
            n_clusters: count_active_clusters(&prep.weights, config.clusters.as_deref()),
            n_obs: prep.n,
            n_events: prep.active_events,
            weight_kind: prep.weight_kind,
            n_obs_raw,
            n_active: prep.n_active,
            n_eff: prep.n_eff,
            converged: newton.converged,
            iterations: newton.iterations,
            alpha: config.alpha,
            encoding: None,
            dropped_intercept: false,
            km_transform_at_events,
            schoenfeld_weights: post.schoenfeld_weights,
        })
    }

    /// Fit a Cox Proportional Hazards model from a Wilkinson–Rogers RHS formula string and
    /// a zero-copy [`TableView`].
    ///
    /// Uses [`Formula::materialize_with_aux`] to atomically listwise-align `duration_col`,
    /// `event_col`, `weights`, `strata`, `clusters`, and formula predictors (excluding
    /// `duration_col` and `event_col` from `~ .` wildcard expansion and rejecting `±Inf`
    /// unconditionally). Automatically strips any formula-generated `(Intercept)` column
    /// (which is absorbed into the nonparametric baseline hazard $h_0(t)$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `config.missing` is `MissingPolicy::Propagate`, formula parsing,
    /// auxiliary alignment, column extraction, or Cox estimation fails.
    pub fn fit_formula(
        formula: &str,
        table: &TableView<'_>,
        duration_col: &str,
        event_col: &str,
        config: &CoxConfig,
    ) -> SoResult<CoxPhFit> {
        config
            .missing
            .validate_for_estimation("CoxPhModel::fit_formula")?;
        let n_raw = table.nrows();
        config.validate_aux_lengths(n_raw)?;

        let normalized = if formula.contains('~') {
            formula.to_owned()
        } else {
            format!("~ {formula}")
        };
        let parsed = Formula::parse(&normalized)?;
        validate_cox_formula_clauses(formula, &parsed, "CoxPhModel::fit_formula")?;
        let aux_table_cols = [duration_col, event_col];
        validate_formula_lossless_i64_excluding(
            &parsed,
            table,
            &aux_table_cols,
            "CoxPhModel::fit_formula",
        )?;

        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm =
            parsed.materialize_with_aux(table, config.missing, &aux_numeric, &aux_table_cols)?;

        let durations = extract_duration_column_lossless_kept(
            table,
            duration_col,
            &dm.kept_rows,
            "CoxPhModel::fit_formula",
        )?;
        let events = extract_event_column_kept(table, event_col, &dm.kept_rows)?;

        // Drop `(Intercept)` if generated by the formula.
        let has_int = dm.col_names.first().is_some_and(|c| c == "(Intercept)");
        let (x_mat, col_names) = if has_int {
            let p_eff = dm.ncols().saturating_sub(1);
            if p_eff == 0 {
                return Err(SoError::InvalidInput(
                    "CoxPhModel::fit_formula requires at least one non-intercept covariate"
                        .to_owned(),
                ));
            }
            let stripped = Mat::from_fn(dm.nrows(), p_eff, |i, j| dm.x[(i, j + 1)]);
            (stripped, dm.col_names[1..].to_vec())
        } else {
            (dm.x.clone(), dm.col_names.clone())
        };

        let mut eff_cfg = subset_cox_config(config, &dm.kept_rows, n_raw)?;
        eff_cfg.col_names = Some(col_names);

        let mut fit = Self::fit_inner(x_mat.as_ref(), &durations, &events, &eff_cfg, n_raw)?;
        fit.encoding = Some(dm.encoding);
        fit.dropped_intercept = has_int;
        Ok(fit)
    }

    /// Fit an unpenalized right-censored Cox Proportional Hazards model (`Efron` or `Breslow`
    /// ties) aligned to `rows` and return composable [`Estimate`] handles (log-hazard-ratio
    /// scale) for all $p$ covariates sharing one [`StageIdentity`].
    ///
    /// Computes exact $O(np)$ Breslow or Efron Lin–Wei score residuals $U_i(\hat{\beta}) =
    /// w_i R_i^{\text{score}}(\hat{\beta})$ and signed contributions
    /// $c_i = \hat{I}(\hat{\beta})^{-1} U_i(\hat{\beta})$ (`dfbeta`) via exact equilibrated
    /// Cholesky solves (never Moore–Penrose pseudoinverse). Zero-weight rows are excluded from
    /// declared `Support` and mapped to `0.0` on the root [`so_infer::Sample`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if `config.tie_method == TieMethod::Exact` or
    /// `config.penalizer > 0.0`, [`SoError::ConvergenceFailure`] if Newton–Raphson does not
    /// converge, [`SoError::SingularMatrix`] on collinear covariates, or
    /// [`SoError::NumericalInstability`] on monotone likelihood / partial separation.
    pub fn estimate_all(
        rows: &Rows,
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        config: &CoxConfig,
    ) -> SoResult<Vec<Estimate>> {
        config
            .missing
            .validate_for_estimation("CoxPhModel::estimate_all")?;
        let n_raw = rows.len();
        if n_raw < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhModel::estimate_all".to_owned(),
                required: 2,
                actual: n_raw,
            });
        }
        if x.nrows() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "CoxPhModel::estimate_all rows vs x".to_owned(),
                expected: n_raw,
                actual: x.nrows(),
            });
        }
        if durations.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "durations".to_owned(),
                expected: n_raw,
                actual: durations.len(),
            });
        }
        if events.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "events".to_owned(),
                expected: n_raw,
                actual: events.len(),
            });
        }
        let p_in = x.ncols();
        if p_in == 0 {
            return Err(SoError::InvalidInput(
                "design matrix must have at least one covariate column".to_owned(),
            ));
        }
        config.validate_aux_lengths(n_raw)?;

        if config.missing == MissingPolicy::Omit {
            let x_cols: Vec<Vec<f64>> = (0..p_in)
                .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
                .collect();
            let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p_in + 2);
            scan_cols.push(("durations", durations));
            for col in &x_cols {
                scan_cols.push(("x", col.as_slice()));
            }
            if let Some(w_raw) = config.weights.as_slice() {
                scan_cols.push(("weights", w_raw));
            }
            let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
            if kept_rows.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "CoxPhModel::estimate_all".to_owned(),
                    required: 2,
                    actual: kept_rows.len(),
                });
            }
            let cfg_sub = subset_cox_config(config, &kept_rows, n_raw)?;
            let rows_kept = rows.select_local_indices(&kept_rows)?;
            if kept_rows.len() == n_raw {
                return Self::estimate_all(&rows_kept, x, durations, events, &cfg_sub);
            }
            let n_ret = kept_rows.len();
            let x_sub = Mat::from_fn(n_ret, p_in, |r, j| x[(kept_rows[r], j)]);
            let dur_sub: Vec<f64> = kept_rows.iter().map(|&i| durations[i]).collect();
            let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| events[i]).collect();
            return Self::estimate_all(&rows_kept, x_sub.as_ref(), &dur_sub, &ev_sub, &cfg_sub);
        }

        let n = n_raw;
        let eff_cfg = prepare_estimate_cox_config(n, config, "CoxPhModel::estimate_all")?;
        let prep = CoxPrepared::from_inputs(x, durations, events, &eff_cfg)?;
        let p = prep.p;
        let col_names = resolve_col_names(p, eff_cfg.col_names.as_deref())?;

        let active_indices: Vec<usize> = (0..n).filter(|&i| prep.weights[i] > 0.0).collect();
        if active_indices.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhModel::estimate_all active positive-weight rows".to_owned(),
                required: 2,
                actual: active_indices.len(),
            });
        }
        let n_active_events = active_indices.iter().filter(|&&i| prep.events[i]).count();
        if n_active_events == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhModel::estimate_all active uncensored events".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let active_rows = rows.select_local_indices(&active_indices)?;

        let newton = run_penalized_newton(
            p,
            0.0,
            0.0,
            eff_cfg.max_iter,
            eff_cfg.tol,
            |b, need_info| prep.eval_ll_grad_info(b, need_info),
        )?;
        let fisher = validate_and_factor_cox_fisher(
            newton.info_null.as_ref(),
            newton.info_final.as_ref(),
            "CoxPhModel::estimate_all",
        )?;
        if !newton.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "Cox partial-likelihood Newton-Raphson".to_owned(),
                iterations: newton.iterations,
                detail: format!(
                    "partial likelihood Newton-Raphson failed to converge within {} iterations",
                    eff_cfg.max_iter
                ),
            });
        }

        let post = compute_cox_postfit(&prep, &newton.beta)?;
        let s = &prep.col_scales;
        let beta_orig: Vec<f64> = newton
            .beta
            .iter()
            .zip(s.iter())
            .map(|(&b, &sj)| b / sj)
            .collect();

        // Solve exact dfbeta signed contributions c_i = I(beta_hat)^{-1} (w_i * R_i^score)
        // in equilibrated coordinates via batched Cholesky solve, then unscale by exact pow2 `s[j]`.
        let n_active = active_indices.len();
        let u_mat = Mat::from_fn(p, n_active, |j, act_pos| {
            let orig_i = active_indices[act_pos];
            prep.weights[orig_i] * post.score_res[(orig_i, j)]
        });
        let c_mat = fisher.solve_mat(u_mat.as_ref())?;
        let mut c_cols = vec![vec![0.0_f64; n_active]; p];
        for j in 0..p {
            let sj = s[j];
            for act_pos in 0..n_active {
                let cij = c_mat[(j, act_pos)] / sj;
                if !cij.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "CoxPhModel::estimate_all: non-finite signed contribution at active row {act_pos}, covariate {j}"
                    )));
                }
                c_cols[j][act_pos] = cij;
            }
        }

        // LOCO CR0 identifiability check on active rows.
        let mut row_clusters: Vec<Option<usize>> = vec![None; n];
        if let Some(code_iter) = active_rows.cluster_codes() {
            for (&orig_i, code) in active_indices.iter().zip(code_iter) {
                row_clusters[orig_i] = Some(code);
            }
        }
        let cr0_restrictions = check_cox_loco_cr0(
            &active_rows,
            &row_clusters,
            &prep.weights,
            &prep.events,
            newton.info_null.as_ref(),
            "CoxPhModel::estimate_all",
            |row_local_cl, g_active| {
                let info_breslow = if eff_cfg.tie_method == TieMethod::Breslow {
                    newton.info_null.clone()
                } else {
                    let none_excl = vec![false; n];
                    prep.eval_null_info_with_method(&none_excl, TieMethod::Breslow)?
                        .1
                };
                prep.compute_breslow_cluster_bounds(
                    row_local_cl,
                    g_active,
                    info_breslow.as_ref(),
                    "CoxPhModel::estimate_all",
                )
            },
            |excluded| prep.eval_null_info_excluding(excluded),
        )?;

        let (checks, assumptions) = cox_evidence_disclosures(
            "CoxPhModel",
            eff_cfg.tie_method,
            newton.iterations,
            fisher.min_rel_eig,
            n_active_events,
            n_active,
            None,
        );
        let stage = StageIdentity::new();
        let mut out = Vec::with_capacity(p);
        for j in 0..p {
            let mut est = Estimate::from_stage_contributions_two_part(
                &active_rows,
                &stage,
                "cox_ph",
                beta_orig[j],
                0.0,
                0.0,
                &c_cols[j],
                format!("cox_ph[{}]", col_names[j]),
            )?;
            if let Some(ref reason) = cr0_restrictions[j] {
                est = est.with_cr0_restriction(reason.clone(), 1)?;
            }
            est = est.with_evidence_disclosures(checks.clone(), assumptions.clone())?;
            out.push(est);
        }
        Ok(out)
    }

    /// Fit an unpenalized right-censored Cox Proportional Hazards model aligned to `rows` and
    /// extract the composable [`Estimate`] (log-hazard-ratio scale) for `target_col` (`0..x.ncols()`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `target_col >= x.ncols()`, or any error from
    /// [`CoxPhModel::estimate_all`].
    pub fn estimate(
        rows: &Rows,
        x: MatRef<'_, f64>,
        durations: &[f64],
        events: &[bool],
        target_col: usize,
        config: &CoxConfig,
    ) -> SoResult<Estimate> {
        if target_col >= x.ncols() {
            return Err(SoError::InvalidInput(format!(
                "CoxPhModel::estimate: target_col {target_col} out of bounds for {} covariate(s)",
                x.ncols()
            )));
        }
        let mut all = Self::estimate_all(rows, x, durations, events, config)?;
        Ok(all.swap_remove(target_col))
    }

    /// Fit an unpenalized right-censored Cox Proportional Hazards model from a Wilkinson–Rogers
    /// RHS formula string against a zero-copy [`TableView`], verifying `unit_col` alignment
    /// against `rows` and returning a composable [`Estimate`] for `term`.
    ///
    /// Automatically strips any formula-generated `(Intercept)` column and maps rows retained
    /// after formula missingness and zero-weight filtering onto the root [`so_infer::Sample`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `unit_col` mismatch, missing/ambiguous `term`, unsupported tie
    /// method or penalizer, separation, or estimation failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "Formula-backed CoxPhModel composable inference signature specifying rows, formula, table, unit/duration/event columns, target term, and config"
    )]
    pub fn estimate_formula(
        rows: &Rows,
        formula: &str,
        table: &TableView<'_>,
        unit_col: &str,
        duration_col: &str,
        event_col: &str,
        term: &str,
        config: &CoxConfig,
    ) -> SoResult<Estimate> {
        rows.verify_table_ids(table, unit_col)?;
        config
            .missing
            .validate_for_estimation("CoxPhModel::estimate_formula")?;
        let n_raw = table.nrows();
        config.validate_aux_lengths(n_raw)?;

        let normalized = if formula.contains('~') {
            formula.to_owned()
        } else {
            format!("~ {formula}")
        };
        let parsed = Formula::parse(&normalized)?;
        validate_cox_formula_clauses(formula, &parsed, "CoxPhModel::estimate_formula")?;
        let aux_table_cols = [unit_col, duration_col, event_col];
        validate_formula_lossless_i64_excluding(
            &parsed,
            table,
            &aux_table_cols,
            "CoxPhModel::estimate_formula",
        )?;

        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        if let Some(w_raw) = config.weights.as_slice() {
            aux_numeric.push(("weights", w_raw));
        }
        let dm =
            parsed.materialize_with_aux(table, config.missing, &aux_numeric, &aux_table_cols)?;

        let durations = extract_duration_column_lossless_kept(
            table,
            duration_col,
            &dm.kept_rows,
            "CoxPhModel::estimate_formula",
        )?;
        let events = extract_event_column_kept(table, event_col, &dm.kept_rows)?;

        let has_int = dm.col_names.first().is_some_and(|c| c == "(Intercept)");
        let (x_mat, col_names) = if has_int {
            let p_eff = dm.ncols().saturating_sub(1);
            if p_eff == 0 {
                return Err(SoError::InvalidInput(
                    "CoxPhModel::estimate_formula requires at least one non-intercept covariate"
                        .to_owned(),
                ));
            }
            let stripped = Mat::from_fn(dm.nrows(), p_eff, |i, j| dm.x[(i, j + 1)]);
            (stripped, dm.col_names[1..].to_vec())
        } else {
            (dm.x.clone(), dm.col_names.clone())
        };

        let mut matched: Option<usize> = None;
        for (idx, name) in col_names.iter().enumerate() {
            if name == term {
                if matched.is_some() {
                    return Err(SoError::InvalidInput(format!(
                        "CoxPhModel::estimate_formula: term `{term}` matched multiple design columns"
                    )));
                }
                matched = Some(idx);
            }
        }
        let target_col = matched.ok_or_else(|| {
            SoError::InvalidInput(format!(
                "CoxPhModel::estimate_formula: term `{term}` not found in design columns {col_names:?}"
            ))
        })?;

        let rows_kept = rows.select_local_indices(&dm.kept_rows)?;
        let mut eff_cfg = subset_cox_config(config, &dm.kept_rows, n_raw)?;
        eff_cfg.col_names = Some(col_names);

        Self::estimate(
            &rows_kept,
            x_mat.as_ref(),
            &durations,
            &events,
            target_col,
            &eff_cfg,
        )
    }
}

impl CoxPhFit {
    /// Predict centered partial hazard $\exp\bigl((x_i - \bar{x})^\top \hat{\beta}\bigr)$
    /// matching `lifelines.CoxPHFitter.predict_partial_hazard` and R `predict.coxph(type = "risk")`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid `x`.
    pub fn predict_partial_hazard(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "CoxPhFit::predict_partial_hazard columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        let n = x.nrows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let x_c = Mat::from_fn(n, p, |i, j| x[(i, j)] - self.x_mean[j]);
        let mut out = mat_vec_mul(x_c.as_ref(), &self.coefficients)?;
        for v in &mut out {
            *v = v.exp();
        }
        Ok(out)
    }

    /// Predict the uncentered linear predictor $x_i^\top \hat{\beta}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid `x`.
    pub fn predict_linear_predictor(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "CoxPhFit::predict_linear_predictor columns".to_owned(),
                expected: p,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("x", x)?;
        if x.nrows() == 0 {
            return Ok(Vec::new());
        }
        mat_vec_mul(x, &self.coefficients)
    }

    /// Predict subject-specific survival probabilities $\hat{S}(t \mid x_i) = \exp(-\hat{H}_{0,s}(t) e^{x_i^\top \hat{\beta}})$
    /// across query `times`, returning a `(x.nrows(), times.len())` matrix.
    ///
    /// Uses `stratum_id` (defaulting to the first/only stratum when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch, non-finite inputs, or unknown `stratum_id`.
    pub fn predict_survival_function(
        &self,
        x: MatRef<'_, f64>,
        times: &[f64],
        stratum_id: Option<usize>,
    ) -> SoResult<Mat<f64>> {
        validate_finite_slice("times", times)?;
        let ph = self.predict_partial_hazard(x)?;
        let baseline = match stratum_id {
            Some(sid) => self
                .baseline_hazards
                .iter()
                .find(|b| b.stratum_id == sid)
                .ok_or_else(|| {
                    SoError::InvalidInput(format!("stratum_id {sid} not found in CoxPhFit"))
                })?,
            None => self.baseline_hazards.first().ok_or_else(|| {
                SoError::InvalidInput("CoxPhFit has no fitted baseline hazards".to_owned())
            })?,
        };

        let n = x.nrows();
        let m = times.len();
        let h0_at_times: Vec<f64> = times
            .iter()
            .map(|&t| baseline.centered_cum_hazard_at(t))
            .collect();

        let mut surv = Mat::<f64>::zeros(n, m);
        for (i, &ph_i) in ph.iter().enumerate() {
            for (k, &h0) in h0_at_times.iter().enumerate() {
                surv[(i, k)] = (-h0 * ph_i).exp().clamp(0.0, 1.0);
            }
        }
        Ok(surv)
    }

    /// Run the Grambsch–Therneau (1994) proportional hazards assumption test using scaled
    /// Schoenfeld residuals (matching R `survival::cox.zph`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if fewer than 2 events exist or `ZphTransform::Log` encounters a non-positive event time.
    pub fn cox_zph_test(&self, transform: ZphTransform) -> SoResult<CoxZphResult> {
        cox_zph_test(self, transform)
    }

    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll =
            self.weight_kind != WeightKind::Sampling && self.log_partial_likelihood.is_finite();
        let df_model = self.coefficients.len() as f64;
        let n_eff = if self.n_eff > 0.0 {
            self.n_eff
        } else {
            self.n_obs as f64
        };
        let df_resid = (n_eff - df_model).max(0.0);
        let ll = self.log_partial_likelihood;
        FitDiagnostics {
            n_obs: self.n_obs,
            df_model,
            df_resid,
            log_likelihood: has_ll.then_some(ll),
            aic: has_ll.then_some(-2.0 * ll + 2.0 * df_model),
            bic: (has_ll && self.n_events > 0)
                .then_some(-2.0 * ll + df_model * (self.n_events as f64).ln()),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: self.weight_kind,
            n_raw: Some(if self.n_obs_raw > 0 {
                self.n_obs_raw
            } else {
                self.n_obs
            }),
            n_active: Some(if self.n_active > 0 {
                self.n_active
            } else {
                self.n_obs
            }),
            n_eff: Some(n_eff),
        }
    }

    /// Build a formatted [`SummaryTable`] of fitted Cox PH log-hazard ratios and model diagnostics.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let mut metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Events".to_owned(), format!("{}", self.n_events)),
        ];
        if self.weight_kind != WeightKind::Uniform {
            metadata.push(("Weights".to_owned(), format!("{}", self.weight_kind)));
            metadata.push(("Active obs".to_owned(), format!("{}", self.n_active)));
            metadata.push(("Effective N".to_owned(), format!("{:.2}", self.n_eff)));
        }
        if self.weight_kind != WeightKind::Sampling {
            metadata.push((
                "Partial log-likelihood".to_owned(),
                format!("{:.4}", self.log_partial_likelihood),
            ));
        }
        metadata.push(("Concordance".to_owned(), format!("{:.4}", self.concordance)));
        if self.weight_kind != WeightKind::Sampling {
            metadata.push((
                "LR test".to_owned(),
                format!(
                    "{:.4} (p = {:.4})",
                    self.lr_test.statistic, self.lr_test.p_value
                ),
            ));
        }
        metadata.push((
            "Wald test".to_owned(),
            format!(
                "{:.4} (p = {:.4})",
                self.wald_test.statistic, self.wald_test.p_value
            ),
        ));
        if self.weight_kind != WeightKind::Sampling {
            metadata.push((
                "Score test".to_owned(),
                format!(
                    "{:.4} (p = {:.4})",
                    self.score_test.statistic, self.score_test.p_value
                ),
            ));
        }
        let mut notes = vec![format!("Tie method: {:?}", self.tie_method)];
        if self.robust {
            notes.push("Standard errors: Lin-Wei robust/clustered sandwich".to_owned());
        } else {
            notes.push("Standard errors: inverse observed information".to_owned());
        }
        if self.weight_kind == WeightKind::Sampling {
            notes.push(
                "Sampling weights: pseudo-partial-likelihood; LR and Score chi2 tests omitted"
                    .to_owned(),
            );
        }
        build_summary_table(&SummarySpec {
            title: "Cox Proportional Hazards Results",
            metadata,
            col_names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            z_values: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
            notes,
        })
    }
}

impl TabularFit for CoxPhFit {
    fn model_label(&self) -> String {
        "Cox PH".to_owned()
    }

    fn coefficient_rows(&self) -> Vec<CoefficientRow> {
        let p = self.coefficients.len();
        (0..p)
            .map(|j| CoefficientRow {
                name: self.col_names[j].clone(),
                estimate: self.coefficients[j],
                std_error: self.std_errors[j],
                statistic: self.z_values[j],
                p_value: self.p_values[j],
                conf_int: self.conf_int[j],
            })
            .collect()
    }

    fn vcov_kind(&self) -> VcovKind {
        if let Some(groups) = self.n_clusters {
            VcovKind::Clustered {
                groups,
                small_sample_correction: false,
            }
        } else if self.robust {
            VcovKind::HC0
        } else {
            VcovKind::Homoskedastic
        }
    }

    fn fit_diagnostics(&self) -> FitDiagnostics {
        self.diagnostics()
    }

    fn extra_gof_metrics(&self) -> Vec<(String, f64)> {
        let mut metrics = vec![("Events".to_owned(), self.n_events as f64)];
        if self.concordance.is_finite() {
            metrics.push(("Concordance".to_owned(), self.concordance));
        }
        metrics
    }
}

impl CoxPhFit {
    /// Return the active covariance estimator tag (`Clustered`, `HC0`, or `Homoskedastic`).
    #[must_use]
    pub fn vcov_kind(&self) -> VcovKind {
        if let Some(groups) = self.n_clusters {
            VcovKind::Clustered {
                groups,
                small_sample_correction: false,
            }
        } else if self.robust {
            VcovKind::HC0
        } else {
            VcovKind::Homoskedastic
        }
    }
}

impl HypothesisTarget for CoxPhFit {
    fn param_names(&self) -> &[String] {
        &self.col_names
    }

    fn params(&self) -> &[f64] {
        &self.coefficients
    }

    fn vcov(&self) -> SoResult<MatRef<'_, f64>> {
        Ok(self.vcov.as_ref())
    }

    fn vcov_kind(&self) -> VcovKind {
        Self::vcov_kind(self)
    }

    fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    fn residual_df(&self) -> Option<f64> {
        None
    }

    fn is_full_rank(&self) -> bool {
        vcov_is_full_rank(self.vcov.as_ref(), self.coefficients.len())
    }
}

impl SingleIndexPredictor for CoxPhFit {
    fn eval_link_hyperdual(&self, eta: HyperDual, scale: PredictScale) -> SoResult<HyperDual> {
        match scale {
            PredictScale::Link => Ok(eta),
            PredictScale::Response => {
                let hd = eta.exp();
                if !hd.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "CoxPhFit relative hazard exp(eta) overflowed at eta = {}",
                        eta.val
                    )));
                }
                Ok(hd)
            }
        }
    }

    fn formula_encoding(&self) -> Option<&FormulaEncoding> {
        self.encoding.as_ref()
    }

    fn materialize_design(
        &self,
        newdata: &TableView<'_>,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<SingleIndexDesign> {
        missing.validate_for_estimation("CoxPhFit::materialize_design")?;
        let n_raw = newdata.nrows();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhFit::materialize_design".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if let Some(off) = offset_override {
            if off.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "offset override".to_owned(),
                    expected: n_raw,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }

        let (mut x, offset, kept_rows) = if let Some(enc) = &self.encoding {
            let pred_enc = enc.predictor_only(false, offset_override.is_none());
            let dm = pred_enc.transform_with_policy(newdata, missing)?;
            let strip =
                self.dropped_intercept && dm.col_names.first().is_some_and(|c| c == "(Intercept)");
            let x = if strip {
                let p_eff = dm.x.ncols().saturating_sub(1);
                Mat::from_fn(dm.x.nrows(), p_eff, |i, j| dm.x[(i, j + 1)])
            } else {
                dm.x
            };
            let offset = match offset_override {
                Some(off) => Some(dm.kept_rows.iter().map(|&r| off[r]).collect()),
                None => dm.offset,
            };
            (x, offset, dm.kept_rows)
        } else {
            materialize_raw_survival_design(&self.col_names, newdata, missing, offset_override)?
        };

        // Match `CoxPhFit::predict_partial_hazard`, R `predict.coxph`, and `lifelines`:
        // evaluate centered relative hazard `exp((x_i - x_mean)^T beta)`.
        if self.x_mean.len() == x.ncols() {
            for j in 0..x.ncols() {
                let m = self.x_mean[j];
                for i in 0..x.nrows() {
                    x[(i, j)] -= m;
                }
            }
        }
        Ok((x, offset, kept_rows))
    }

    fn materialize_dual_design(
        &self,
        newdata: &TableView<'_>,
        var_name: &str,
        missing: MissingPolicy,
        offset_override: Option<&[f64]>,
    ) -> SoResult<DualDesignEval> {
        missing.validate_for_estimation("CoxPhFit::materialize_dual_design")?;
        let n_raw = newdata.nrows();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxPhFit::materialize_dual_design".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if let Some(off) = offset_override {
            if off.len() != n_raw {
                return Err(SoError::DimensionMismatch {
                    context: "offset override".to_owned(),
                    expected: n_raw,
                    actual: off.len(),
                });
            }
            validate_finite_slice("offset", off)?;
        }

        let mut eval = if let Some(enc) = &self.encoding {
            let pred_enc = enc.predictor_only(false, offset_override.is_none());
            let mut eval = pred_enc.transform_dual_wrt(newdata, var_name, missing)?;
            if self.dropped_intercept && eval.col_names.first().is_some_and(|c| c == "(Intercept)")
            {
                let n = eval.x.nrows();
                let p_eff = eval.x.ncols().saturating_sub(1);
                eval.x = Mat::from_fn(n, p_eff, |i, j| eval.x[(i, j + 1)]);
                eval.dx = Mat::from_fn(n, p_eff, |i, j| eval.dx[(i, j + 1)]);
                eval.col_names = eval.col_names[1..].to_vec();
            }
            if let Some(off) = offset_override {
                eval.offset = Some(eval.kept_rows.iter().map(|&r| off[r]).collect());
                eval.doffset = Some(vec![0.0; eval.kept_rows.len()]);
            }
            eval
        } else {
            materialize_raw_survival_dual_design(
                &self.col_names,
                newdata,
                var_name,
                missing,
                offset_override,
            )?
        };

        // Center x by training weighted mean `self.x_mean`; leave `eval.dx` unchanged
        // because d(x_{ij} - x_mean_j)/dx_k == dx_{ij}/dx_k.
        if self.x_mean.len() == eval.x.ncols() {
            for j in 0..eval.x.ncols() {
                let m = self.x_mean[j];
                for i in 0..eval.x.nrows() {
                    eval.x[(i, j)] -= m;
                }
            }
        }
        Ok(eval)
    }
}

pub(crate) fn extract_raw_numeric_col_allow_nan(
    name: &str,
    col: ColumnView<'_>,
) -> SoResult<Vec<f64>> {
    const MAX_EXACT_I64: u64 = 1_u64 << 53;
    match col {
        ColumnView::F64(s) => {
            for (index, &v) in s.iter().enumerate() {
                if v.is_infinite() {
                    return Err(SoError::NonFiniteInput {
                        name: name.to_owned(),
                        index,
                    });
                }
            }
            Ok(s.to_vec())
        }
        ColumnView::I64(s) => {
            let mut out = Vec::with_capacity(s.len());
            for (index, &v) in s.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT_I64 {
                    return Err(SoError::InvalidInput(format!(
                        "integer value {v} in column `{name}` at row {index} exceeds exact f64 precision (2^53)"
                    )));
                }
                out.push(v as f64);
            }
            Ok(out)
        }
        ColumnView::Bool(s) => Ok(s.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
        ColumnView::Categorical { .. } => Err(SoError::InvalidInput(format!(
            "raw-column survival predictor `{name}` requires numeric data; refit via fit_formula for categorical predictors"
        ))),
    }
}

pub(crate) fn materialize_raw_survival_design(
    col_names: &[String],
    newdata: &TableView<'_>,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<SingleIndexDesign> {
    let n_raw = newdata.nrows();
    let mut cols: Vec<(&str, Vec<f64>)> = Vec::with_capacity(col_names.len());
    for name in col_names {
        let col = newdata.column(name)?;
        cols.push((name.as_str(), extract_raw_numeric_col_allow_nan(name, col)?));
    }
    let pairs: Vec<(&str, &[f64])> = cols.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let kept_rows = if pairs.is_empty() {
        (0..n_raw).collect()
    } else {
        missing.listwise_kept_rows(n_raw, &pairs)?
    };
    let n_kept = kept_rows.len();
    let p = col_names.len();
    let mut x = Mat::<f64>::zeros(n_kept, p);
    for (j, (_, vals)) in cols.iter().enumerate() {
        for (i, &r) in kept_rows.iter().enumerate() {
            x[(i, j)] = vals[r];
        }
    }
    let offset = offset_override.map(|off| kept_rows.iter().map(|&r| off[r]).collect());
    Ok((x, offset, kept_rows))
}

pub(crate) fn materialize_raw_survival_dual_design(
    col_names: &[String],
    newdata: &TableView<'_>,
    var_name: &str,
    missing: MissingPolicy,
    offset_override: Option<&[f64]>,
) -> SoResult<DualDesignEval> {
    let target_col = newdata.column(var_name)?;
    if matches!(
        target_col,
        ColumnView::Bool(_) | ColumnView::Categorical { .. }
    ) {
        return Err(SoError::InvalidInput(format!(
            "slopes are undefined for non-numeric variable `{var_name}` (dtype `{}`); use comparisons() instead",
            target_col.dtype_name()
        )));
    }
    let (x, offset, kept_rows) =
        materialize_raw_survival_design(col_names, newdata, missing, offset_override)?;
    let n_kept = kept_rows.len();
    let p = col_names.len();
    let mut dx = Mat::<f64>::zeros(n_kept, p);
    for (j, name) in col_names.iter().enumerate() {
        if name == var_name {
            for i in 0..n_kept {
                dx[(i, j)] = 1.0;
            }
        }
    }
    let doffset = offset.as_ref().map(|o| vec![0.0; o.len()]);
    Ok(DualDesignEval {
        x,
        dx,
        col_names: col_names.to_vec(),
        iv_endog: None,
        offset,
        doffset,
        kept_rows,
    })
}

/// Shared Grambsch–Therneau (1994) PH test kernel evaluated from precomputed Schoenfeld
/// residuals, per-event active weights, inverse observed information, and pooled KM survival transform.
struct ZphCoreInput<'a> {
    schoenfeld_times: &'a [f64],
    schoenfeld_weights: &'a [f64],
    schoenfeld_residuals: MatRef<'a, f64>,
    scaled_schoenfeld_residuals: MatRef<'a, f64>,
    naive_vcov: MatRef<'a, f64>,
    km_transform_at_events: &'a [f64],
    col_names: &'a [String],
    transform: ZphTransform,
}

/// Compute weighted mean $\bar{y}_w$, centered residuals $y_k - \bar{y}_w$, and weighted
/// sum of squares $\sum_k w_k (y_k - \bar{y}_w)^2$ via compensated summation.
fn weighted_center_and_ss(
    values: &[f64],
    weights: &[f64],
    w_total: f64,
) -> SoResult<(Vec<f64>, f64)> {
    let mean = compensated_dot(weights, values)? / w_total;
    let centered: Vec<f64> = values.iter().map(|&v| v - mean).collect();
    let w_sq: Vec<f64> = weights
        .iter()
        .zip(centered.iter())
        .map(|(&wk, &ck)| wk * ck * ck)
        .collect();
    let ss = neumaier_sum(&w_sq)?;
    Ok((centered, ss))
}

fn cox_zph_core(input: &ZphCoreInput<'_>) -> SoResult<CoxZphResult> {
    let d = input.schoenfeld_times.len();
    let p = input.col_names.len();
    if d < 2 {
        return Err(SoError::InsufficientObservations {
            context: "cox_zph_test (events)".to_owned(),
            required: 2,
            actual: d,
        });
    }
    let w = input.schoenfeld_weights;
    let w_total = neumaier_sum(w)?;
    if !w_total.is_finite() || w_total <= 0.0 {
        return Err(SoError::InvalidInput(
            "cox_zph_test: total active event weight must be strictly positive".to_owned(),
        ));
    }

    let g: Vec<f64> = match input.transform {
        ZphTransform::KaplanMeier => input.km_transform_at_events.to_vec(),
        ZphTransform::Rank => {
            // Weighted mid-ranks matching expanded `rank(times)` under Frequency weights
            // and scale-invariant under Analytic weights (since centering removes additive shifts).
            let mut ranks = vec![0.0_f64; d];
            let mut pos = 0usize;
            let mut w_prev = 0.0_f64;
            while pos < d {
                let t = input.schoenfeld_times[pos];
                let start = pos;
                let mut w_tie = 0.0_f64;
                while pos < d && input.schoenfeld_times[pos] == t {
                    w_tie += w[pos];
                    pos += 1;
                }
                let avg_rank = w_prev + 0.5 * w_tie;
                for slot in &mut ranks[start..pos] {
                    *slot = avg_rank;
                }
                w_prev += w_tie;
            }
            ranks
        }
        ZphTransform::Identity => input.schoenfeld_times.to_vec(),
        ZphTransform::Log => {
            let mut out = Vec::with_capacity(d);
            for (idx, &t) in input.schoenfeld_times.iter().enumerate() {
                if t <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "ZphTransform::Log requires strictly positive event times; got {t} at event {idx}"
                    )));
                }
                out.push(t.ln());
            }
            out
        }
    };

    let (g_centered, g_ss) = weighted_center_and_ss(&g, w, w_total)?;
    if g_ss <= 0.0 || !g_ss.is_finite() {
        return Err(SoError::InvalidInput(
            "cox_zph_test: transformed event times have zero variance".to_owned(),
        ));
    }
    let g_norm = g_ss.sqrt();

    // u = sum_k w_k (g_k - g_bar_w) s_k, where s_k are unscaled Schoenfeld residuals.
    let wg_centered: Vec<f64> = w
        .iter()
        .zip(g_centered.iter())
        .map(|(&wk, &gk)| wk * gk)
        .collect();
    let u = mat_vec_mul(input.schoenfeld_residuals.transpose(), &wg_centered)?;

    // Scaled Schoenfeld numerator v = I^{-1} u; global T = (W_ev / g_ss_w) * u^T I^{-1} u.
    let v = mat_vec_mul(input.naive_vcov, &u)?;
    let global_stat = ((w_total / g_ss) * dot(&u, &v)?).max(0.0);
    let global_df = p as f64;
    let global_test = HypothesisTest {
        test_name: "Grambsch-Therneau Global PH Test".to_owned(),
        statistic: global_stat,
        p_value: chisq_sf(global_stat, global_df)?,
        df: Some(global_df),
        alternative: Alternative::TwoSided,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    };

    // Per-covariate chi-square T_j = (W_ev / g_ss_w) * v_j^2 / (I^{-1})_{jj} and weighted Pearson rho_j.
    let mut covariates = Vec::with_capacity(p);
    let mut r_col = vec![0.0_f64; d];
    for j in 0..p {
        let var_j = input.naive_vcov[(j, j)];
        let chisq_j = if var_j > 0.0 {
            ((w_total / g_ss) * v[j] * v[j] / var_j).max(0.0)
        } else {
            0.0
        };
        let p_j = chisq_sf(chisq_j, 1.0)?;

        // Weighted Pearson correlation between g_centered and scaled_schoenfeld[:, j].
        for (k, dst) in r_col.iter_mut().enumerate() {
            *dst = input.scaled_schoenfeld_residuals[(k, j)];
        }
        let (r_centered, r_ss) = weighted_center_and_ss(&r_col, w, w_total)?;
        let r_norm = r_ss.max(0.0).sqrt();
        let rho_j = if r_norm > 0.0 {
            (compensated_dot(&wg_centered, &r_centered)? / (g_norm * r_norm)).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        covariates.push(ZphCovariateRow {
            name: input.col_names[j].clone(),
            rho: rho_j,
            chisq: chisq_j,
            df: 1.0,
            p_value: p_j,
        });
    }

    Ok(CoxZphResult {
        transform: input.transform,
        covariates,
        global_test,
    })
}

/// Perform the Grambsch–Therneau (1994) proportional hazards assumption test on a fitted
/// [`CoxPhFit`], returning both per-covariate 1-df $\chi^2$ tests and the global $p$-df $\chi^2$
/// test matching R `survival::cox.zph`.
///
/// # Errors
///
/// Returns [`SoError::UnsupportedOperation`] under [`WeightKind::Sampling`] (classical
/// inverse-information $\chi^2$ score tests are invalid under survey sampling weights), or
/// [`SoError`] if fewer than 2 events exist, time transformation fails (e.g., `Log` on
/// non-positive times), or transformed times have zero variance.
pub fn cox_zph_test(fit: &CoxPhFit, transform: ZphTransform) -> SoResult<CoxZphResult> {
    if fit.weight_kind == WeightKind::Sampling {
        return Err(SoError::UnsupportedOperation(
            "cox_zph_test does not support WeightKind::Sampling: classical inverse-information chi2 score tests are invalid under survey sampling weights"
                .to_owned(),
        ));
    }
    let unit_fallback;
    let w_slice: &[f64] = if fit.schoenfeld_weights.len() == fit.schoenfeld_times.len() {
        &fit.schoenfeld_weights
    } else {
        unit_fallback = vec![1.0_f64; fit.schoenfeld_times.len()];
        &unit_fallback
    };
    cox_zph_core(&ZphCoreInput {
        schoenfeld_times: &fit.schoenfeld_times,
        schoenfeld_weights: w_slice,
        schoenfeld_residuals: fit.schoenfeld_residuals.as_ref(),
        scaled_schoenfeld_residuals: fit.scaled_schoenfeld_residuals.as_ref(),
        naive_vcov: fit.naive_vcov.as_ref(),
        km_transform_at_events: &fit.km_transform_at_events,
        col_names: &fit.col_names,
        transform,
    })
}

/// Perform the Grambsch–Therneau (1994) proportional hazards assumption test evaluated directly
/// at a user-supplied coefficient vector `coef` without refitting [`CoxPhModel`].
///
/// Evaluates the exact observed information $I(\beta)$, inverse information $I(\beta)^{-1}$,
/// unscaled and scaled Schoenfeld residuals, and per-covariate + global $\chi^2$ tests at the
/// exact supplied `coef`, honoring `config` (`tie_method`, `strata`, `weights`, `missing`,
/// `penalizer`, `l1_ratio`, `col_names`).
///
/// # Errors
///
/// Returns [`SoError::UnsupportedOperation`] under [`WeightKind::Sampling`], or [`SoError`] on
/// `MissingPolicy::Propagate`, invalid inputs, dimension mismatch between `coef` and `x.ncols()`,
/// non-finite `coef`, fewer than 2 events, singular observed information, or invalid time transform.
pub fn cox_zph_test_with_coef(
    x: MatRef<'_, f64>,
    durations: &[f64],
    events: &[bool],
    coef: &[f64],
    config: &CoxConfig,
    transform: ZphTransform,
) -> SoResult<CoxZphResult> {
    config
        .missing
        .validate_for_estimation("cox_zph_test_with_coef")?;
    if config.weights.kind() == WeightKind::Sampling {
        return Err(SoError::UnsupportedOperation(
            "cox_zph_test_with_coef does not support WeightKind::Sampling: classical inverse-information chi2 score tests are invalid under survey sampling weights"
                .to_owned(),
        ));
    }
    let n_raw = durations.len();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: "cox_zph_test_with_coef".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if events.len() != n_raw {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n_raw,
            actual: events.len(),
        });
    }
    if x.nrows() != n_raw {
        return Err(SoError::DimensionMismatch {
            context: "design matrix rows".to_owned(),
            expected: n_raw,
            actual: x.nrows(),
        });
    }
    let p_in = x.ncols();
    if p_in == 0 {
        return Err(SoError::InvalidInput(
            "design matrix must have at least one covariate column".to_owned(),
        ));
    }
    if coef.len() != p_in {
        return Err(SoError::DimensionMismatch {
            context: "cox_zph_test_with_coef coef".to_owned(),
            expected: p_in,
            actual: coef.len(),
        });
    }
    validate_finite_slice("coef", coef)?;
    config.validate_aux_lengths(n_raw)?;

    if config.missing == MissingPolicy::Omit {
        let x_cols: Vec<Vec<f64>> = (0..p_in)
            .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
            .collect();
        let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p_in + 2);
        scan_cols.push(("durations", durations));
        for col in &x_cols {
            scan_cols.push(("x", col.as_slice()));
        }
        if let Some(w_raw) = config.weights.as_slice() {
            scan_cols.push(("weights", w_raw));
        }
        let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
        let cfg_sub = subset_cox_config(config, &kept_rows, n_raw)?;
        if kept_rows.len() == n_raw {
            return cox_zph_test_with_coef(x, durations, events, coef, &cfg_sub, transform);
        }
        let n_ret = kept_rows.len();
        let x_sub = Mat::from_fn(n_ret, p_in, |r, j| x[(kept_rows[r], j)]);
        let dur_sub: Vec<f64> = kept_rows.iter().map(|&i| durations[i]).collect();
        let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| events[i]).collect();
        return cox_zph_test_with_coef(
            x_sub.as_ref(),
            &dur_sub,
            &ev_sub,
            coef,
            &cfg_sub,
            transform,
        );
    }

    let prep = CoxPrepared::from_inputs(x, durations, events, config)?;
    let p = prep.p;

    let col_names = resolve_col_names(p, config.col_names.as_deref())?;
    let coef_eq: Vec<f64> = coef
        .iter()
        .zip(prep.col_scales.iter())
        .map(|(&b, &s)| b * s)
        .collect();
    let (_, _, mut info) = prep.eval_ll_grad_info(&coef_eq, true)?;
    let lambda2 = config.penalizer * (1.0 - config.l1_ratio);
    if lambda2 > 0.0 {
        for j in 0..p {
            info[(j, j)] += lambda2;
        }
    }
    let naive_vcov = invert_symmetric_spd(info.as_ref(), "cox_zph_test_with_coef")?;
    let post = compute_cox_postfit(&prep, &coef_eq)?;

    let w_ev_total = neumaier_sum(&post.schoenfeld_weights)?;
    let scaled_schoenfeld = post.scaled_schoenfeld(&coef_eq, naive_vcov.as_ref(), w_ev_total)?;

    let km_pooled = KaplanMeier::fit_weighted(
        durations,
        events,
        &config.weights,
        MissingPolicy::Raise,
        config.alpha,
        KmCiMethod::LogLog,
    )?;
    let km_transform_at_events: Vec<f64> = post
        .schoenfeld_times
        .iter()
        .map(|&t| 1.0 - km_pooled.survival_at(t))
        .collect();

    cox_zph_core(&ZphCoreInput {
        schoenfeld_times: &post.schoenfeld_times,
        schoenfeld_weights: &post.schoenfeld_weights,
        schoenfeld_residuals: post.schoenfeld_res.as_ref(),
        scaled_schoenfeld_residuals: scaled_schoenfeld.as_ref(),
        naive_vcov: naive_vcov.as_ref(),
        km_transform_at_events: &km_transform_at_events,
        col_names: &col_names,
        transform,
    })
}

// ============================================================================
// Andersen–Gill Counting-Process Time-Varying Covariate Cox Model
// ============================================================================

/// Andersen–Gill counting-process `(start, stop, event)` time-varying Cox model namespace.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoxTimeVarying;

/// Fitted Andersen–Gill counting-process time-varying Cox regression model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoxTimeVaryingFit {
    /// Estimated log-hazard-ratio coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Hazard ratios $\exp(\hat{\beta}_j)$.
    pub hazard_ratios: Vec<f64>,
    /// Active covariance matrix (subject-clustered robust when `id` or `robust` is set, else `naive_vcov`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Classical inverse observed information covariance $I(\hat{\beta})^{-1}$.
    #[serde(with = "serde_mat")]
    pub naive_vcov: Mat<f64>,
    /// Lin–Wei / Andersen–Gill subject-clustered sandwich covariance.
    #[serde(with = "serde_mat")]
    pub robust_vcov: Mat<f64>,
    /// Active standard errors.
    pub std_errors: Vec<f64>,
    /// Wald $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided Wald p-values.
    pub p_values: Vec<f64>,
    /// Parameter confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Maximized unpenalized partial log-likelihood $\ell(\hat{\beta})$.
    pub log_partial_likelihood: f64,
    /// Null partial log-likelihood $\ell(0)$.
    pub null_log_partial_likelihood: f64,
    /// Global likelihood-ratio test.
    pub lr_test: HypothesisTest,
    /// Global Wald test.
    pub wald_test: HypothesisTest,
    /// Global score test.
    pub score_test: HypothesisTest,
    /// Per-stratum baseline cumulative hazards.
    pub baseline_hazards: Vec<StratumBaseline>,
    /// Interval-level score residuals $\in \mathbb{R}^{n_{\text{intervals}} \times p}$.
    #[serde(with = "serde_mat")]
    pub score_residuals: Mat<f64>,
    /// Weighted covariate means used for centering.
    pub x_mean: Vec<f64>,
    /// Covariate column names.
    pub col_names: Vec<String>,
    /// Number of counting-process intervals.
    pub n_intervals: usize,
    /// Number of distinct subjects (equals `n_intervals` when `id` is omitted).
    pub n_subjects: usize,
    /// Number of uncensored events.
    pub n_events: usize,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Raw input interval count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight interval count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Whether the solver converged cleanly.
    pub converged: bool,
    /// Outer Newton iterations completed.
    pub iterations: usize,
    /// Significance level $\alpha$.
    pub alpha: f64,
}

impl CoxTimeVaryingFit {
    /// Return standardized [`FitDiagnostics`] including ADR-005 weight semantics and sample counts.
    #[must_use]
    pub fn diagnostics(&self) -> FitDiagnostics {
        let has_ll =
            self.weight_kind != WeightKind::Sampling && self.log_partial_likelihood.is_finite();
        let df_model = self.coefficients.len() as f64;
        let n_eff = if self.n_eff > 0.0 {
            self.n_eff
        } else {
            self.n_intervals as f64
        };
        let ll = self.log_partial_likelihood;
        FitDiagnostics {
            n_obs: self.n_intervals,
            df_model,
            df_resid: (n_eff - df_model).max(0.0),
            log_likelihood: has_ll.then_some(ll),
            aic: has_ll.then_some(-2.0 * ll + 2.0 * df_model),
            bic: (has_ll && self.n_events > 0)
                .then_some(-2.0 * ll + df_model * (self.n_events as f64).ln()),
            r_squared: None,
            adj_r_squared: None,
            converged: self.converged,
            iterations: self.iterations,
            weight_kind: self.weight_kind,
            n_raw: Some(if self.n_obs_raw > 0 {
                self.n_obs_raw
            } else {
                self.n_intervals
            }),
            n_active: Some(if self.n_active > 0 {
                self.n_active
            } else {
                self.n_intervals
            }),
            n_eff: Some(n_eff),
        }
    }
}

struct AgStratum {
    stratum_id: usize,
    /// Interval indices sorted descending by `stop`.
    by_stop_desc: Vec<usize>,
    /// Interval indices sorted descending by `start`.
    by_start_desc: Vec<usize>,
    /// Distinct event times in **descending** order with event indices `(time, Vec<usize>)`.
    event_blocks_desc: Vec<(f64, Vec<usize>)>,
}

struct AgPrepared {
    n: usize,
    p: usize,
    x_centered_rm: Vec<f64>,
    x_mean: Vec<f64>,
    start: Vec<f64>,
    stop: Vec<f64>,
    events: Vec<bool>,
    weights: Vec<f64>,
    weight_kind: WeightKind,
    strata: Vec<AgStratum>,
    tie_method: TieMethod,
}

impl AgPrepared {
    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        let base = i * self.p;
        &self.x_centered_rm[base..(base + self.p)]
    }

    fn eval_ll_grad_info(
        &self,
        beta: &[f64],
        need_info: bool,
    ) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let p = self.p;
        let x_rm = mat_ref_row_major(&self.x_centered_rm, self.n, p)?;
        let mut eta = vec![0.0_f64; self.n];
        mat_vec_mul_into(x_rm, beta, &mut eta)?;
        for (i, &lin) in eta.iter().enumerate() {
            if self.weights[i] > 0.0 && (!lin.is_finite() || lin.abs() > 500.0) {
                return Err(SoError::NumericalInstability(
                    "Andersen-Gill linear predictor overflowed safe exp range".to_owned(),
                ));
            }
        }

        let mut ll = 0.0_f64;
        let mut grad = vec![0.0_f64; p];
        let mut info = Mat::<f64>::zeros(p, p);

        let mut s1 = vec![0.0_f64; p];
        let mut s2 = vec![0.0_f64; p * p];
        let mut d1 = vec![0.0_f64; p];
        let mut d2 = vec![0.0_f64; p * p];
        let mut xd = vec![0.0_f64; p];
        let mut xbar = vec![0.0_f64; p];
        let mut active = vec![false; self.n];
        let mut active_list: Vec<usize> = Vec::new();

        for stratum in &self.strata {
            if stratum.event_blocks_desc.is_empty() {
                continue;
            }
            let eta_shift = stratum
                .by_stop_desc
                .iter()
                .map(|&i| eta[i])
                .fold(f64::NEG_INFINITY, f64::max);

            let mut s0 = 0.0_f64;
            let mut s0_peak = 0.0_f64;
            let mut removed_s0 = 0.0_f64;
            s1.fill(0.0);
            s2.fill(0.0);
            active_list.clear();

            let mut add_ptr = 0usize;
            let mut rem_ptr = 0usize;
            let n_s = stratum.by_stop_desc.len();

            for (t_ev, ev_indices) in &stratum.event_blocks_desc {
                let t_ev = *t_ev;

                // 1. Add intervals with stop_i > t_ev that are already active at t_ev (start_i < t_ev).
                //    Intervals with start_i >= t_ev are skipped permanently since t_ev decreases.
                while add_ptr < n_s {
                    let idx = stratum.by_stop_desc[add_ptr];
                    if self.stop[idx] > t_ev {
                        if self.start[idx] < t_ev {
                            active[idx] = true;
                            active_list.push(idx);
                            let ri = self.weights[idx] * (eta[idx] - eta_shift).exp();
                            let xi = self.row(idx);
                            s0 += ri;
                            s0_peak = s0_peak.max(s0);
                            for a in 0..p {
                                let xia = xi[a];
                                s1[a] += ri * xia;
                                if need_info {
                                    let base = a * p;
                                    for b in a..p {
                                        s2[base + b] += ri * xia * xi[b];
                                    }
                                }
                            }
                        }
                        add_ptr += 1;
                    } else {
                        break;
                    }
                }

                // 2. Remove intervals exiting the descending risk set: start_i >= t_ev.
                let mut need_rebuild = false;
                while rem_ptr < n_s {
                    let idx = stratum.by_start_desc[rem_ptr];
                    if self.start[idx] >= t_ev {
                        if active[idx] {
                            active[idx] = false;
                            let ri = self.weights[idx] * (eta[idx] - eta_shift).exp();
                            removed_s0 += ri;
                            if need_rebuild || ri > 0.25 * s0 || removed_s0 > 0.1 * s0 {
                                need_rebuild = true;
                            } else {
                                let xi = self.row(idx);
                                s0 -= ri;
                                for a in 0..p {
                                    let xia = xi[a];
                                    s1[a] -= ri * xia;
                                    if need_info {
                                        let base = a * p;
                                        for b in a..p {
                                            s2[base + b] -= ri * xia * xi[b];
                                        }
                                    }
                                }
                            }
                        }
                        rem_ptr += 1;
                    } else {
                        break;
                    }
                }

                // 3. Cancellation-proof exact recomputation when removals threaten precision.
                if need_rebuild || s0 <= 1e-6 * s0_peak {
                    active_list.retain(|&idx| active[idx]);
                    s0 = 0.0;
                    s1.fill(0.0);
                    s2.fill(0.0);
                    for &idx in &active_list {
                        let ri = self.weights[idx] * (eta[idx] - eta_shift).exp();
                        let xi = self.row(idx);
                        s0 += ri;
                        for a in 0..p {
                            let xia = xi[a];
                            s1[a] += ri * xia;
                            if need_info {
                                let base = a * p;
                                for b in a..p {
                                    s2[base + b] += ri * xia * xi[b];
                                }
                            }
                        }
                    }
                    removed_s0 = 0.0;
                    s0_peak = s0;
                }

                // 4. Add censored intervals ending at t_ev; defer event rows to Step 6 so (s0, s1, s2)
                //    equals exact s_after (R(t_ev) \ E_{t_ev}) with zero d_k subtraction.
                while add_ptr < n_s {
                    let idx = stratum.by_stop_desc[add_ptr];
                    if self.stop[idx] == t_ev {
                        if !self.events[idx] {
                            active[idx] = true;
                            active_list.push(idx);
                            let ri = self.weights[idx] * (eta[idx] - eta_shift).exp();
                            let xi = self.row(idx);
                            s0 += ri;
                            s0_peak = s0_peak.max(s0);
                            for a in 0..p {
                                let xia = xi[a];
                                s1[a] += ri * xia;
                                if need_info {
                                    let base = a * p;
                                    for b in a..p {
                                        s2[base + b] += ri * xia * xi[b];
                                    }
                                }
                            }
                        }
                        add_ptr += 1;
                    } else {
                        break;
                    }
                }

                // 5. Accumulate event block sums at t_ev.
                let m_ev = ev_indices.len();
                let mut w_ev = 0.0_f64;
                let mut e_d = 0.0_f64;
                let mut d0 = 0.0_f64;
                d1.fill(0.0);
                d2.fill(0.0);
                xd.fill(0.0);
                for &i in ev_indices {
                    let wi = self.weights[i];
                    let ei = eta[i] - eta_shift;
                    let ri = wi * ei.exp();
                    let xi = self.row(i);
                    w_ev += wi;
                    e_d += wi * ei;
                    d0 += ri;
                    for a in 0..p {
                        let xia = xi[a];
                        xd[a] += wi * xia;
                        d1[a] += ri * xia;
                        if need_info {
                            let base = a * p;
                            for b in a..p {
                                d2[base + b] += ri * xia * xi[b];
                            }
                        }
                    }
                }

                match self.tie_method {
                    TieMethod::Breslow => {
                        let s_tot_0 = s0 + d0;
                        if s_tot_0 <= 0.0 || !s_tot_0.is_finite() {
                            return Err(SoError::NumericalInstability(
                                "Andersen-Gill risk-set denominator vanished".to_owned(),
                            ));
                        }
                        ll += e_d - w_ev * s_tot_0.ln();
                        for a in 0..p {
                            let xba = (s1[a] + d1[a]) / s_tot_0;
                            xbar[a] = xba;
                            grad[a] += xd[a] - w_ev * xba;
                        }
                        if need_info {
                            for a in 0..p {
                                let base = a * p;
                                for b in a..p {
                                    let v =
                                        (s2[base + b] + d2[base + b]) / s_tot_0 - xbar[a] * xbar[b];
                                    info[(b, a)] += w_ev * v;
                                }
                            }
                        }
                    }
                    TieMethod::Exact => {
                        if m_ev == 1 {
                            let s_tot_0 = s0 + d0;
                            if s_tot_0 <= 0.0 || !s_tot_0.is_finite() {
                                return Err(SoError::NumericalInstability(
                                    "Andersen-Gill exact risk-set denominator vanished".to_owned(),
                                ));
                            }
                            ll += e_d - s_tot_0.ln();
                            for a in 0..p {
                                let xba = (s1[a] + d1[a]) / s_tot_0;
                                xbar[a] = xba;
                                grad[a] += xd[a] - xba;
                            }
                            if need_info {
                                for a in 0..p {
                                    let base = a * p;
                                    for b in a..p {
                                        let v = (s2[base + b] + d2[base + b]) / s_tot_0
                                            - xbar[a] * xbar[b];
                                        info[(b, a)] += v;
                                    }
                                }
                            }
                        } else {
                            active_list.retain(|&idx| active[idx]);
                            let mut risk_set = Vec::with_capacity(active_list.len() + m_ev);
                            risk_set.extend_from_slice(&active_list);
                            risk_set.extend_from_slice(ev_indices);
                            let (log_ed, mu_d, sig_d) = exact_tie_block_dp(
                                &self.x_centered_rm,
                                p,
                                &risk_set,
                                &eta,
                                eta_shift,
                                m_ev,
                                need_info,
                            )?;
                            ll += e_d - log_ed;
                            for a in 0..p {
                                grad[a] += xd[a] - mu_d[a];
                            }
                            if need_info {
                                for a in 0..p {
                                    for b in a..p {
                                        info[(b, a)] += sig_d[(b, a)];
                                    }
                                }
                            }
                        }
                    }
                    TieMethod::Efron => {
                        ll += e_d;
                        for a in 0..p {
                            grad[a] += xd[a];
                        }
                        if self.weight_kind == WeightKind::Frequency {
                            let m_freq = w_ev.round() as u64;
                            if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                                let mf = m_freq as f64;
                                for l in 0..m_freq {
                                    let rem_frac = ((m_freq - l) as f64) / mf;
                                    let a_l = s0 + rem_frac * d0;
                                    if a_l <= 0.0 || !a_l.is_finite() {
                                        return Err(SoError::NumericalInstability(
                                            "Andersen-Gill Efron denominator vanished".to_owned(),
                                        ));
                                    }
                                    ll -= a_l.ln();
                                    for a in 0..p {
                                        let xba = (s1[a] + rem_frac * d1[a]) / a_l;
                                        xbar[a] = xba;
                                        grad[a] -= xba;
                                    }
                                    if need_info {
                                        for a in 0..p {
                                            let base = a * p;
                                            for b in a..p {
                                                let c_ab = s2[base + b] + rem_frac * d2[base + b];
                                                let v = c_ab / a_l - xbar[a] * xbar[b];
                                                info[(b, a)] += v;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let mom = efron_freq_moments(s0, d0, m_freq)?;
                                ll -= mom.j0;
                                for a in 0..p {
                                    grad[a] -= mom.j1 * s1[a] + mom.k1 * d1[a];
                                }
                                if need_info {
                                    for a in 0..p {
                                        let base = a * p;
                                        let s1a = s1[a];
                                        let d1a = d1[a];
                                        for b in a..p {
                                            let s1b = s1[b];
                                            let term1 =
                                                mom.j1 * s2[base + b] + mom.k1 * d2[base + b];
                                            let term2 = mom.j2 * s1a * s1b
                                                + mom.k2 * (s1a * d1[b] + d1a * s1b)
                                                + mom.l2 * d1a * d1[b];
                                            info[(b, a)] += term1 - term2;
                                        }
                                    }
                                }
                            }
                        } else {
                            let w_bar = w_ev / (m_ev as f64);
                            for l in 0..m_ev {
                                let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                                let a_l = s0 + rem_frac * d0;
                                if a_l <= 0.0 || !a_l.is_finite() {
                                    return Err(SoError::NumericalInstability(
                                        "Andersen-Gill Efron denominator vanished".to_owned(),
                                    ));
                                }
                                ll -= w_bar * a_l.ln();
                                for a in 0..p {
                                    let xba = (s1[a] + rem_frac * d1[a]) / a_l;
                                    xbar[a] = xba;
                                    grad[a] -= w_bar * xba;
                                }
                                if need_info {
                                    for a in 0..p {
                                        let base = a * p;
                                        for b in a..p {
                                            let c_ab = s2[base + b] + rem_frac * d2[base + b];
                                            let v = c_ab / a_l - xbar[a] * xbar[b];
                                            info[(b, a)] += w_bar * v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 6. Merge event rows into the active risk set for strictly earlier event times.
                for &idx in ev_indices {
                    active[idx] = true;
                    active_list.push(idx);
                }
                s0 += d0;
                s0_peak = s0_peak.max(s0);
                for a in 0..p {
                    s1[a] += d1[a];
                    if need_info {
                        let base = a * p;
                        for b in a..p {
                            s2[base + b] += d2[base + b];
                        }
                    }
                }
            }

            // Clear active flags for next stratum.
            for &idx in &stratum.by_stop_desc {
                active[idx] = false;
            }
        }

        if need_info {
            mirror_lower_to_upper_in_place(info.as_mut())?;
        }

        Ok((ll, grad, info))
    }

    /// Evaluate observed null Fisher information $\hat{I}_{(-g)}(0)$ at $\beta = 0$ excluding
    /// episodes marked `excluded[i] == true`, returning `(remaining_events, info_minus_g)`.
    fn eval_null_info_excluding(&self, excluded: &[bool]) -> SoResult<(usize, Mat<f64>)> {
        self.eval_null_info_with_method(excluded, self.tie_method)
    }

    /// Evaluate observed null Fisher information $\hat{I}_{(-g)}(0)$ at $\beta = 0$ using
    /// `tie_method` with per-stratum mean centering on non-excluded episodes so between-stratum
    /// shifts cannot introduce catastrophic cancellation.
    fn eval_null_info_with_method(
        &self,
        excluded: &[bool],
        tie_method: TieMethod,
    ) -> SoResult<(usize, Mat<f64>)> {
        let p = self.p;
        let mut info = Mat::<f64>::zeros(p, p);
        let mut rem_events = 0usize;

        let mut active = vec![false; self.n];
        let mut active_list: Vec<usize> = Vec::new();
        let mut s1 = vec![0.0_f64; p];
        let mut s2 = vec![0.0_f64; p * p];
        let mut d1 = vec![0.0_f64; p];
        let mut d2 = vec![0.0_f64; p * p];
        let mut xbar = vec![0.0_f64; p];
        let mut x_mean_s = vec![0.0_f64; p];
        let mut xc = vec![0.0_f64; p];

        for stratum in &self.strata {
            let mut w_s = 0.0_f64;
            x_mean_s.fill(0.0);
            for &idx in &stratum.by_stop_desc {
                if excluded[idx] {
                    continue;
                }
                let wi = self.weights[idx];
                if wi <= 0.0 {
                    continue;
                }
                w_s += wi;
                let xi = self.row(idx);
                for a in 0..p {
                    x_mean_s[a] += wi * xi[a];
                }
            }
            if w_s <= 0.0 {
                continue;
            }
            for slot in &mut x_mean_s {
                *slot /= w_s;
            }

            let n_s = stratum.by_stop_desc.len();
            let mut s0 = 0.0_f64;
            let mut s0_peak = 0.0_f64;
            let mut removed_s0 = 0.0_f64;
            s1.fill(0.0);
            s2.fill(0.0);
            active_list.clear();
            let mut add_ptr = 0usize;
            let mut rem_ptr = 0usize;

            for (t_ev, ev_indices) in &stratum.event_blocks_desc {
                let t_ev = *t_ev;
                while add_ptr < n_s {
                    let idx = stratum.by_stop_desc[add_ptr];
                    if self.stop[idx] > t_ev {
                        if self.start[idx] < t_ev && !excluded[idx] && self.weights[idx] > 0.0 {
                            active[idx] = true;
                            active_list.push(idx);
                            let wi = self.weights[idx];
                            let xi = self.row(idx);
                            for a in 0..p {
                                xc[a] = xi[a] - x_mean_s[a];
                            }
                            s0 += wi;
                            s0_peak = s0_peak.max(s0);
                            for a in 0..p {
                                let xia = xc[a];
                                s1[a] += wi * xia;
                                let base = a * p;
                                for b in a..p {
                                    s2[base + b] += wi * xia * xc[b];
                                }
                            }
                        }
                        add_ptr += 1;
                    } else {
                        break;
                    }
                }
                let mut need_rebuild = false;
                while rem_ptr < n_s {
                    let idx = stratum.by_start_desc[rem_ptr];
                    if self.start[idx] >= t_ev {
                        if active[idx] {
                            active[idx] = false;
                            let wi = self.weights[idx];
                            removed_s0 += wi;
                            if need_rebuild || wi > 0.25 * s0 || removed_s0 > 0.1 * s0 {
                                need_rebuild = true;
                            } else {
                                let xi = self.row(idx);
                                for a in 0..p {
                                    xc[a] = xi[a] - x_mean_s[a];
                                }
                                s0 -= wi;
                                for a in 0..p {
                                    let xia = xc[a];
                                    s1[a] -= wi * xia;
                                    let base = a * p;
                                    for b in a..p {
                                        s2[base + b] -= wi * xia * xc[b];
                                    }
                                }
                            }
                        }
                        rem_ptr += 1;
                    } else {
                        break;
                    }
                }
                if need_rebuild || s0 <= 1e-6 * s0_peak {
                    active_list.retain(|&idx| active[idx]);
                    s0 = 0.0;
                    s1.fill(0.0);
                    s2.fill(0.0);
                    for &idx in &active_list {
                        let wi = self.weights[idx];
                        let xi = self.row(idx);
                        for a in 0..p {
                            xc[a] = xi[a] - x_mean_s[a];
                        }
                        s0 += wi;
                        for a in 0..p {
                            let xia = xc[a];
                            s1[a] += wi * xia;
                            let base = a * p;
                            for b in a..p {
                                s2[base + b] += wi * xia * xc[b];
                            }
                        }
                    }
                    removed_s0 = 0.0;
                    s0_peak = s0;
                }
                while add_ptr < n_s {
                    let idx = stratum.by_stop_desc[add_ptr];
                    if self.stop[idx] == t_ev {
                        if !self.events[idx] && !excluded[idx] && self.weights[idx] > 0.0 {
                            active[idx] = true;
                            active_list.push(idx);
                            let wi = self.weights[idx];
                            let xi = self.row(idx);
                            for a in 0..p {
                                xc[a] = xi[a] - x_mean_s[a];
                            }
                            s0 += wi;
                            s0_peak = s0_peak.max(s0);
                            for a in 0..p {
                                let xia = xc[a];
                                s1[a] += wi * xia;
                                let base = a * p;
                                for b in a..p {
                                    s2[base + b] += wi * xia * xc[b];
                                }
                            }
                        }
                        add_ptr += 1;
                    } else {
                        break;
                    }
                }

                let mut m_ev = 0usize;
                let mut w_ev = 0.0_f64;
                let mut d0 = 0.0_f64;
                d1.fill(0.0);
                d2.fill(0.0);
                for &i in ev_indices {
                    if excluded[i] || self.weights[i] <= 0.0 {
                        continue;
                    }
                    let wi = self.weights[i];
                    let xi = self.row(i);
                    for a in 0..p {
                        xc[a] = xi[a] - x_mean_s[a];
                    }
                    m_ev += 1;
                    w_ev += wi;
                    d0 += wi;
                    for a in 0..p {
                        let xia = xc[a];
                        d1[a] += wi * xia;
                        let base = a * p;
                        for b in a..p {
                            d2[base + b] += wi * xia * xc[b];
                        }
                    }
                }
                if m_ev == 0 {
                    continue;
                }
                rem_events += m_ev;
                match tie_method {
                    TieMethod::Breslow | TieMethod::Exact => {
                        let s_tot_0 = s0 + d0;
                        if s_tot_0 > 0.0 && s_tot_0.is_finite() {
                            for a in 0..p {
                                xbar[a] = (s1[a] + d1[a]) / s_tot_0;
                            }
                            for a in 0..p {
                                let base = a * p;
                                for b in a..p {
                                    let v =
                                        (s2[base + b] + d2[base + b]) / s_tot_0 - xbar[a] * xbar[b];
                                    info[(b, a)] += w_ev * v;
                                }
                            }
                        }
                    }
                    TieMethod::Efron => {
                        if self.weight_kind == WeightKind::Frequency {
                            let m_freq = w_ev.round() as u64;
                            if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                                let mf = m_freq as f64;
                                for l in 0..m_freq {
                                    let rem_frac = ((m_freq - l) as f64) / mf;
                                    let a_l = s0 + rem_frac * d0;
                                    if a_l > 0.0 && a_l.is_finite() {
                                        for a in 0..p {
                                            xbar[a] = (s1[a] + rem_frac * d1[a]) / a_l;
                                        }
                                        for a in 0..p {
                                            let base = a * p;
                                            for b in a..p {
                                                let c_ab = s2[base + b] + rem_frac * d2[base + b];
                                                let v = c_ab / a_l - xbar[a] * xbar[b];
                                                info[(b, a)] += v;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let mom = efron_freq_moments(s0, d0, m_freq)?;
                                for a in 0..p {
                                    let base = a * p;
                                    let s1a = s1[a];
                                    let d1a = d1[a];
                                    for b in a..p {
                                        let s1b = s1[b];
                                        let term1 = mom.j1 * s2[base + b] + mom.k1 * d2[base + b];
                                        let term2 = mom.j2 * s1a * s1b
                                            + mom.k2 * (s1a * d1[b] + d1a * s1b)
                                            + mom.l2 * d1a * d1[b];
                                        info[(b, a)] += term1 - term2;
                                    }
                                }
                            }
                        } else {
                            let w_bar = w_ev / (m_ev as f64);
                            for l in 0..m_ev {
                                let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                                let a_l = s0 + rem_frac * d0;
                                if a_l > 0.0 && a_l.is_finite() {
                                    for a in 0..p {
                                        xbar[a] = (s1[a] + rem_frac * d1[a]) / a_l;
                                    }
                                    for a in 0..p {
                                        let base = a * p;
                                        for b in a..p {
                                            let c_ab = s2[base + b] + rem_frac * d2[base + b];
                                            let v = c_ab / a_l - xbar[a] * xbar[b];
                                            info[(b, a)] += w_bar * v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for &idx in ev_indices {
                    if !excluded[idx] && self.weights[idx] > 0.0 {
                        active[idx] = true;
                        active_list.push(idx);
                    }
                }
                s0 += d0;
                s0_peak = s0_peak.max(s0);
                for a in 0..p {
                    s1[a] += d1[a];
                    let base = a * p;
                    for b in a..p {
                        s2[base + b] += d2[base + b];
                    }
                }
            }

            for &idx in &stratum.by_stop_desc {
                active[idx] = false;
            }
        }

        mirror_lower_to_upper_in_place(info.as_mut())?;
        Ok((rem_events, info))
    }

    /// Compute the exact 1-pass prefix-sum Breslow generalized cluster-leverage upper bound
    /// $B_g$ for counting-process Andersen–Gill intervals `(start_i, stop_i]` in
    /// $O(m \log m + m \log G + m p^2)$ time.
    fn compute_breslow_cluster_bounds(
        &self,
        row_local_cl: &[Option<usize>],
        g_active: usize,
        info_breslow: MatRef<'_, f64>,
        context: &str,
    ) -> SoResult<Vec<f64>> {
        let p = self.p;
        let z_rm = whiten_rows_with_eq_chol(
            &self.x_centered_rm,
            &self.weights,
            self.n,
            p,
            info_breslow,
            context,
        )?;

        let mut bounds = vec![0.0_f64; g_active];
        let mut active = vec![false; self.n];
        let mut active_list: Vec<usize> = Vec::new();
        let mut cl_w = vec![0.0_f64; g_active];
        let mut cl_heap: BTreeSet<(u64, usize)> = BTreeSet::new();
        let mut s1_z = vec![0.0_f64; p];
        let mut zbar = vec![0.0_f64; p];
        let mut z_mean_s = vec![0.0_f64; p];
        let mut zc = vec![0.0_f64; p];

        for stratum in &self.strata {
            let mut w_s = 0.0_f64;
            z_mean_s.fill(0.0);
            for &idx in &stratum.by_stop_desc {
                let wi = self.weights[idx];
                if wi <= 0.0 {
                    continue;
                }
                w_s += wi;
                let zi = &z_rm[idx * p..(idx + 1) * p];
                for a in 0..p {
                    z_mean_s[a] += wi * zi[a];
                }
            }
            if w_s <= 0.0 {
                continue;
            }
            for slot in &mut z_mean_s {
                *slot /= w_s;
            }

            let n_s = stratum.by_stop_desc.len();
            let mut s0 = 0.0_f64;
            let mut s0_peak = 0.0_f64;
            let mut s2_tr = 0.0_f64;
            s1_z.fill(0.0);
            cl_w.fill(0.0);
            cl_heap.clear();
            active_list.clear();
            let mut add_ptr = 0usize;
            let mut rem_ptr = 0usize;
            let mut ev_meta_desc: Vec<(f64, f64, Vec<f64>, f64)> = Vec::new();

            for (t_ev, ev_indices) in &stratum.event_blocks_desc {
                let t_ev = *t_ev;
                while add_ptr < n_s {
                    let idx = stratum.by_stop_desc[add_ptr];
                    if self.stop[idx] >= t_ev {
                        let wi = self.weights[idx];
                        if wi > 0.0 {
                            active[idx] = true;
                            active_list.push(idx);
                            let zi = &z_rm[idx * p..(idx + 1) * p];
                            let mut z2 = 0.0_f64;
                            for a in 0..p {
                                let za = zi[a] - z_mean_s[a];
                                zc[a] = za;
                                z2 += za * za;
                            }
                            s0 += wi;
                            s0_peak = s0_peak.max(s0);
                            s2_tr += wi * z2;
                            for a in 0..p {
                                s1_z[a] += wi * zc[a];
                            }
                            if let Some(g) = row_local_cl[idx] {
                                let old_w = cl_w[g];
                                if old_w > 0.0 {
                                    cl_heap.remove(&(old_w.to_bits(), g));
                                }
                                let new_w = old_w + wi;
                                cl_w[g] = new_w;
                                if new_w > 0.0 {
                                    cl_heap.insert((new_w.to_bits(), g));
                                }
                            }
                        }
                        add_ptr += 1;
                    } else {
                        break;
                    }
                }

                let mut need_rebuild = false;
                while rem_ptr < n_s {
                    let idx = stratum.by_start_desc[rem_ptr];
                    if self.start[idx] >= t_ev {
                        if active[idx] {
                            active[idx] = false;
                            let wi = self.weights[idx];
                            if wi > 0.25 * s0 {
                                need_rebuild = true;
                            } else {
                                let zi = &z_rm[idx * p..(idx + 1) * p];
                                let mut z2 = 0.0_f64;
                                for a in 0..p {
                                    let za = zi[a] - z_mean_s[a];
                                    zc[a] = za;
                                    z2 += za * za;
                                }
                                s0 -= wi;
                                s2_tr -= wi * z2;
                                for a in 0..p {
                                    s1_z[a] -= wi * zc[a];
                                }
                                if let Some(g) = row_local_cl[idx] {
                                    let old_w = cl_w[g];
                                    if old_w > 0.0 {
                                        cl_heap.remove(&(old_w.to_bits(), g));
                                    }
                                    let new_w = (old_w - wi).max(0.0);
                                    cl_w[g] = new_w;
                                    if new_w > 0.0 {
                                        cl_heap.insert((new_w.to_bits(), g));
                                    }
                                }
                            }
                        }
                        rem_ptr += 1;
                    } else {
                        break;
                    }
                }

                if need_rebuild || s0 <= 1e-6 * s0_peak {
                    active_list.retain(|&idx| active[idx]);
                    s0 = 0.0;
                    s2_tr = 0.0;
                    s1_z.fill(0.0);
                    cl_w.fill(0.0);
                    cl_heap.clear();
                    for &idx in &active_list {
                        let wi = self.weights[idx];
                        let zi = &z_rm[idx * p..(idx + 1) * p];
                        let mut z2 = 0.0_f64;
                        for a in 0..p {
                            let za = zi[a] - z_mean_s[a];
                            zc[a] = za;
                            z2 += za * za;
                        }
                        s0 += wi;
                        s2_tr += wi * z2;
                        for a in 0..p {
                            s1_z[a] += wi * zc[a];
                        }
                        if let Some(g) = row_local_cl[idx] {
                            cl_w[g] += wi;
                        }
                    }
                    for (g, &wg) in cl_w.iter().enumerate() {
                        if wg > 0.0 {
                            cl_heap.insert((wg.to_bits(), g));
                        }
                    }
                    s0_peak = s0;
                }

                let mut w_ev = 0.0_f64;
                for &i in ev_indices {
                    let wi = self.weights[i];
                    if wi > 0.0 {
                        w_ev += wi;
                    }
                }
                if w_ev <= 0.0 || s0 <= 0.0 || !s0.is_finite() {
                    continue;
                }

                let alpha_st = w_ev / s0;
                let mut zbar_norm2 = 0.0_f64;
                for a in 0..p {
                    let zb = s1_z[a] / s0;
                    zbar[a] = zb;
                    zbar_norm2 += zb * zb;
                }
                let tau_st = (alpha_st * (s2_tr - s0 * zbar_norm2)).max(0.0);
                let g_star = cl_heap
                    .last()
                    .and_then(|&(bits, g_max)| (f64::from_bits(bits) > 0.5 * s0).then_some(g_max));
                if let Some(gs) = g_star {
                    bounds[gs] += tau_st;
                }
                for &i in ev_indices {
                    let wi = self.weights[i];
                    if wi > 0.0
                        && let Some(gi) = row_local_cl[i]
                        && g_star != Some(gi)
                    {
                        bounds[gi] += (wi / w_ev) * tau_st;
                    }
                }
                ev_meta_desc.push((t_ev, alpha_st, zbar.clone(), alpha_st * zbar_norm2));
            }

            for &idx in &stratum.by_stop_desc {
                active[idx] = false;
            }

            if ev_meta_desc.is_empty() {
                continue;
            }
            ev_meta_desc.reverse();
            let k_ev = ev_meta_desc.len();
            let mut ev_times = Vec::with_capacity(k_ev);
            let mut pref_a = vec![0.0_f64; k_ev + 1];
            let mut pref_az = vec![0.0_f64; (k_ev + 1) * p];
            let mut pref_az2 = vec![0.0_f64; k_ev + 1];
            for (k, (t_ev, alpha, zb, az2)) in ev_meta_desc.into_iter().enumerate() {
                ev_times.push(t_ev);
                pref_a[k + 1] = pref_a[k] + alpha;
                pref_az2[k + 1] = pref_az2[k] + az2;
                let prev_base = k * p;
                let next_base = (k + 1) * p;
                for a in 0..p {
                    pref_az[next_base + a] = pref_az[prev_base + a] + alpha * zb[a];
                }
            }

            for &idx in &stratum.by_stop_desc {
                let wi = self.weights[idx];
                if wi <= 0.0 {
                    continue;
                }
                let Some(gi) = row_local_cl[idx] else {
                    continue;
                };
                let k_lo = ev_times.partition_point(|&t| t <= self.start[idx]);
                let k_hi = ev_times.partition_point(|&t| t <= self.stop[idx]);
                if k_lo >= k_hi {
                    continue;
                }
                let da = pref_a[k_hi] - pref_a[k_lo];
                let daz2 = pref_az2[k_hi] - pref_az2[k_lo];
                let az_lo = &pref_az[k_lo * p..(k_lo + 1) * p];
                let az_hi = &pref_az[k_hi * p..(k_hi + 1) * p];
                let zi = &z_rm[idx * p..(idx + 1) * p];
                let mut z2 = 0.0_f64;
                let mut dot = 0.0_f64;
                for a in 0..p {
                    let za = zi[a] - z_mean_s[a];
                    z2 += za * za;
                    dot += za * (az_hi[a] - az_lo[a]);
                }
                let term = (da * z2 - 2.0 * dot + daz2).max(0.0);
                bounds[gi] += 2.0 * wi * term;
            }
        }

        Ok(bounds)
    }
}

/// Compute per-stratum baseline hazards and exact O((n + m) log m) interval score residuals
/// for Andersen–Gill counting-process Cox models via prefix-sum differences over `(start_i, stop_i]`.
fn compute_ag_postfit(
    prep: &AgPrepared,
    beta: &[f64],
) -> SoResult<(Vec<StratumBaseline>, Mat<f64>)> {
    let n = prep.n;
    let p = prep.p;

    let x_rm = mat_ref_row_major(&prep.x_centered_rm, n, p)?;
    let mut eta = vec![0.0_f64; n];
    mat_vec_mul_into(x_rm, beta, &mut eta)?;
    let mean_linpred = dot(&prep.x_mean, beta)?;
    let uncenter_scale = (-mean_linpred).exp();

    let mut baselines = Vec::with_capacity(prep.strata.len());
    let mut score_res = Mat::<f64>::zeros(n, p);
    let mut active = vec![false; n];
    let mut active_list: Vec<usize> = Vec::new();

    for stratum in &prep.strata {
        let n_s = stratum.by_stop_desc.len();
        let n_ev_times = stratum.event_blocks_desc.len();

        // Collect (time, dh, dh_xbar, xbar_avg, dh_ev_self, dh_ev_self_vec) descending, then reverse.
        struct AgEventMeta {
            time: f64,
            dh_full: f64,
            dh_xbar_full: Vec<f64>,
            xbar_avg: Vec<f64>,
            dh_ev_self: f64,
            dh_ev_self_vec: Vec<f64>,
        }

        let mut meta_desc = Vec::with_capacity(n_ev_times);
        let mut s0 = 0.0_f64;
        let mut s0_peak = 0.0_f64;
        let mut removed_s0 = 0.0_f64;
        let mut s1 = vec![0.0_f64; p];
        let mut d1 = vec![0.0_f64; p];
        active_list.clear();
        let mut add_ptr = 0usize;
        let mut rem_ptr = 0usize;

        for (t_ev, ev_indices) in &stratum.event_blocks_desc {
            let t_ev = *t_ev;
            while add_ptr < n_s {
                let idx = stratum.by_stop_desc[add_ptr];
                if prep.stop[idx] > t_ev {
                    if prep.start[idx] < t_ev {
                        active[idx] = true;
                        active_list.push(idx);
                        let ri = prep.weights[idx] * eta[idx].exp();
                        let xi = prep.row(idx);
                        s0 += ri;
                        s0_peak = s0_peak.max(s0);
                        for a in 0..p {
                            s1[a] += ri * xi[a];
                        }
                    }
                    add_ptr += 1;
                } else {
                    break;
                }
            }
            let mut need_rebuild = false;
            while rem_ptr < n_s {
                let idx = stratum.by_start_desc[rem_ptr];
                if prep.start[idx] >= t_ev {
                    if active[idx] {
                        active[idx] = false;
                        let ri = prep.weights[idx] * eta[idx].exp();
                        removed_s0 += ri;
                        if need_rebuild || ri > 0.25 * s0 || removed_s0 > 0.1 * s0 {
                            need_rebuild = true;
                        } else {
                            let xi = prep.row(idx);
                            s0 -= ri;
                            for a in 0..p {
                                s1[a] -= ri * xi[a];
                            }
                        }
                    }
                    rem_ptr += 1;
                } else {
                    break;
                }
            }
            if need_rebuild || s0 <= 1e-6 * s0_peak {
                active_list.retain(|&idx| active[idx]);
                s0 = 0.0;
                s1.fill(0.0);
                for &idx in &active_list {
                    let ri = prep.weights[idx] * eta[idx].exp();
                    let xi = prep.row(idx);
                    s0 += ri;
                    for a in 0..p {
                        s1[a] += ri * xi[a];
                    }
                }
                removed_s0 = 0.0;
                s0_peak = s0;
            }
            while add_ptr < n_s {
                let idx = stratum.by_stop_desc[add_ptr];
                if prep.stop[idx] == t_ev {
                    if !prep.events[idx] {
                        active[idx] = true;
                        active_list.push(idx);
                        let ri = prep.weights[idx] * eta[idx].exp();
                        let xi = prep.row(idx);
                        s0 += ri;
                        s0_peak = s0_peak.max(s0);
                        for a in 0..p {
                            s1[a] += ri * xi[a];
                        }
                    }
                    add_ptr += 1;
                } else {
                    break;
                }
            }

            let m_ev = ev_indices.len();
            let mut w_ev = 0.0_f64;
            let mut d0 = 0.0_f64;
            d1.fill(0.0);
            for &i in ev_indices {
                let wi = prep.weights[i];
                let ri = wi * eta[i].exp();
                let xi = prep.row(i);
                w_ev += wi;
                d0 += ri;
                for a in 0..p {
                    d1[a] += ri * xi[a];
                }
            }

            let mut dh_full = 0.0_f64;
            let mut dh_xbar_full = vec![0.0_f64; p];
            let mut xbar_avg = vec![0.0_f64; p];
            let mut dh_ev_self = 0.0_f64;
            let mut dh_ev_self_vec = vec![0.0_f64; p];

            match prep.tie_method {
                TieMethod::Breslow | TieMethod::Exact => {
                    let s_tot_0 = s0 + d0;
                    dh_full = w_ev / s_tot_0;
                    dh_ev_self = dh_full;
                    for a in 0..p {
                        let xba = (s1[a] + d1[a]) / s_tot_0;
                        xbar_avg[a] = xba;
                        dh_xbar_full[a] = dh_full * xba;
                        dh_ev_self_vec[a] = dh_full * xba;
                    }
                }
                TieMethod::Efron => {
                    if prep.weight_kind == WeightKind::Frequency {
                        let m_freq = w_ev.round() as u64;
                        let mf = m_freq as f64;
                        if m_freq <= EFRON_FREQ_DIRECT_LIMIT {
                            for l in 0..m_freq {
                                let rem_frac = ((m_freq - l) as f64) / mf;
                                let a_l = s0 + rem_frac * d0;
                                let dh_l = 1.0 / a_l;
                                dh_full += dh_l;
                                dh_ev_self += rem_frac * dh_l;
                                for a in 0..p {
                                    let xba = (s1[a] + rem_frac * d1[a]) / a_l;
                                    xbar_avg[a] += xba / mf;
                                    dh_xbar_full[a] += dh_l * xba;
                                    dh_ev_self_vec[a] += rem_frac * dh_l * xba;
                                }
                            }
                        } else {
                            let mom = efron_freq_moments(s0, d0, m_freq)?;
                            dh_full = mom.j1;
                            dh_ev_self = mom.k1;
                            for a in 0..p {
                                xbar_avg[a] = (mom.j1 * s1[a] + mom.k1 * d1[a]) / mf;
                                dh_xbar_full[a] = mom.j2 * s1[a] + mom.k2 * d1[a];
                                dh_ev_self_vec[a] = mom.k2 * s1[a] + mom.l2 * d1[a];
                            }
                        }
                    } else {
                        let w_bar = w_ev / (m_ev as f64);
                        for l in 0..m_ev {
                            let rem_frac = ((m_ev - l) as f64) / (m_ev as f64);
                            let a_l = s0 + rem_frac * d0;
                            let dh_l = w_bar / a_l;
                            dh_full += dh_l;
                            dh_ev_self += rem_frac * dh_l;
                            for a in 0..p {
                                let xba = (s1[a] + rem_frac * d1[a]) / a_l;
                                xbar_avg[a] += xba / (m_ev as f64);
                                dh_xbar_full[a] += dh_l * xba;
                                dh_ev_self_vec[a] += rem_frac * dh_l * xba;
                            }
                        }
                    }
                }
            }

            for &idx in ev_indices {
                active[idx] = true;
                active_list.push(idx);
            }
            s0 += d0;
            s0_peak = s0_peak.max(s0);
            for a in 0..p {
                s1[a] += d1[a];
            }

            meta_desc.push(AgEventMeta {
                time: t_ev,
                dh_full,
                dh_xbar_full,
                xbar_avg,
                dh_ev_self,
                dh_ev_self_vec,
            });
        }
        for &idx in &stratum.by_stop_desc {
            active[idx] = false;
        }

        // Reverse into chronological ascending order and build prefix sums.
        meta_desc.reverse();
        let m_t = meta_desc.len();
        let mut timeline = Vec::with_capacity(m_t);
        let mut centered_cum_h = Vec::with_capacity(m_t);
        let mut uncentered_cum_h = Vec::with_capacity(m_t);
        let mut baseline_surv = Vec::with_capacity(m_t);

        // Prefix arrays of length m_t + 1 (prefix[0] = 0, prefix[k] = sum over 0..k).
        let mut h_pref = vec![0.0_f64; m_t + 1];
        let mut m_pref = vec![vec![0.0_f64; p]; m_t + 1];

        for (k, meta) in meta_desc.iter().enumerate() {
            timeline.push(meta.time);
            let hc = h_pref[k] + meta.dh_full;
            h_pref[k + 1] = hc;
            for a in 0..p {
                m_pref[k + 1][a] = m_pref[k][a] + meta.dh_xbar_full[a];
            }
            centered_cum_h.push(hc);
            let hu = hc * uncenter_scale;
            uncentered_cum_h.push(hu);
            baseline_surv.push((-hu).exp().clamp(0.0, 1.0));
        }

        // Evaluate interval-level score residuals in O(n_s * log m_t * p) via binary search.
        for &i in &stratum.by_stop_desc {
            let xi = prep.row(i);
            let risk_i = eta[i].exp();
            // Active event indices are k with start_i < timeline[k] <= stop_i.
            let k_lo = timeline.partition_point(|&t| t <= prep.start[i]);
            let k_hi = timeline.partition_point(|&t| t <= prep.stop[i]);

            if prep.events[i] {
                // Event occurs at timeline[k_hi - 1] == stop[i].
                let k_ev = k_hi.saturating_sub(1);
                let h_before_ev = h_pref[k_ev] - h_pref[k_lo];
                let meta = &meta_desc[k_ev];
                for a in 0..p {
                    let m_before_ev = m_pref[k_ev][a] - m_pref[k_lo][a];
                    let h_part = (h_before_ev + meta.dh_ev_self) * xi[a]
                        - (m_before_ev + meta.dh_ev_self_vec[a]);
                    score_res[(i, a)] = (xi[a] - meta.xbar_avg[a]) - risk_i * h_part;
                }
            } else {
                let dh_span = h_pref[k_hi] - h_pref[k_lo];
                for a in 0..p {
                    let dm_span = m_pref[k_hi][a] - m_pref[k_lo][a];
                    score_res[(i, a)] = -risk_i * (dh_span * xi[a] - dm_span);
                }
            }
        }

        baselines.push(StratumBaseline {
            stratum_id: stratum.stratum_id,
            timeline,
            cumulative_hazard: uncentered_cum_h,
            centered_cumulative_hazard: centered_cum_h,
            baseline_survival: baseline_surv,
        });
    }

    Ok((baselines, score_res))
}

impl CoxTimeVarying {
    /// Fit an Andersen–Gill counting-process time-varying covariate Cox model on
    /// `(start, stop, event)` intervals with optional subject identifiers `id_opt` for
    /// cluster-by-subject Lin–Wei robust standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if interval endpoints violate `start[i] < stop[i]`, inputs are
    /// non-finite or mismatched, no events occur, or the information matrix is singular.
    pub fn fit(
        x: MatRef<'_, f64>,
        start: &[f64],
        stop: &[f64],
        event: &[bool],
        id_opt: Option<&[usize]>,
        config: &CoxConfig,
    ) -> SoResult<CoxTimeVaryingFit> {
        config
            .missing
            .validate_for_estimation("CoxTimeVarying::fit")?;
        let n_raw = x.nrows();
        let p = x.ncols();
        if n_raw == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxTimeVarying::fit".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "CoxTimeVarying::fit requires at least one covariate column".to_owned(),
            ));
        }
        if start.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "start".to_owned(),
                expected: n_raw,
                actual: start.len(),
            });
        }
        if stop.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "stop".to_owned(),
                expected: n_raw,
                actual: stop.len(),
            });
        }
        if event.len() != n_raw {
            return Err(SoError::DimensionMismatch {
                context: "event".to_owned(),
                expected: n_raw,
                actual: event.len(),
            });
        }
        if let Some(ids) = id_opt
            && ids.len() != n_raw
        {
            return Err(SoError::DimensionMismatch {
                context: "id".to_owned(),
                expected: n_raw,
                actual: ids.len(),
            });
        }
        config.validate_aux_lengths(n_raw)?;

        if config.missing == MissingPolicy::Omit {
            let x_cols: Vec<Vec<f64>> = (0..p)
                .map(|j| (0..n_raw).map(|i| x[(i, j)]).collect())
                .collect();
            let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 3);
            scan_cols.push(("start", start));
            scan_cols.push(("stop", stop));
            for col in &x_cols {
                scan_cols.push(("x", col.as_slice()));
            }
            if let Some(w_raw) = config.weights.as_slice() {
                scan_cols.push(("weights", w_raw));
            }
            let kept_rows = config.missing.listwise_kept_rows(n_raw, &scan_cols)?;
            let cfg_sub = subset_cox_config(config, &kept_rows, n_raw)?;
            if kept_rows.len() == n_raw {
                return Self::fit_inner(x, start, stop, event, id_opt, &cfg_sub, n_raw);
            }
            let n_ret = kept_rows.len();
            let x_sub = Mat::from_fn(n_ret, p, |r, j| x[(kept_rows[r], j)]);
            let start_sub: Vec<f64> = kept_rows.iter().map(|&i| start[i]).collect();
            let stop_sub: Vec<f64> = kept_rows.iter().map(|&i| stop[i]).collect();
            let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| event[i]).collect();
            let id_sub: Option<Vec<usize>> =
                id_opt.map(|ids| kept_rows.iter().map(|&i| ids[i]).collect());
            return Self::fit_inner(
                x_sub.as_ref(),
                &start_sub,
                &stop_sub,
                &ev_sub,
                id_sub.as_deref(),
                &cfg_sub,
                n_raw,
            );
        }

        Self::fit_inner(x, start, stop, event, id_opt, config, n_raw)
    }

    fn fit_inner(
        x: MatRef<'_, f64>,
        start: &[f64],
        stop: &[f64],
        event: &[bool],
        id_opt: Option<&[usize]>,
        config: &CoxConfig,
        n_obs_raw: usize,
    ) -> SoResult<CoxTimeVaryingFit> {
        let n = x.nrows();
        let p = x.ncols();
        let cluster_slice = id_opt.or(config.clusters.as_deref());
        let use_robust = config.robust || cluster_slice.is_some();
        if config.weights.kind() == WeightKind::Sampling && !use_robust {
            return Err(SoError::InvalidInput(
                "CoxTimeVarying with Weights::Sampling requires Lin-Wei robust or cluster-robust sandwich SEs (set `robust = true` or supply `id`/`clusters`)"
                    .to_owned(),
            ));
        }

        validate_finite_mat("x", x)?;
        validate_finite_slice("start", start)?;
        validate_finite_slice("stop", stop)?;
        for i in 0..n {
            if start[i] >= stop[i] {
                return Err(SoError::InvalidInput(format!(
                    "interval {i} must satisfy start < stop, got ({}, {})",
                    start[i], stop[i]
                )));
            }
        }
        config.validate(n)?;

        let col_names = resolve_col_names(p, config.col_names.as_deref())?;
        let prep_w = prepare_typed_weights(&config.weights, n)?;
        let weights = prep_w.values;
        let weight_kind = prep_w.kind;

        let active_event_rows = event
            .iter()
            .zip(weights.iter())
            .filter(|&(&e, &w)| e && w > 0.0)
            .count();
        if active_event_rows == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxTimeVarying::fit (active uncensored events)".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let n_events: usize = if weight_kind == WeightKind::Frequency {
            let mut total: u64 = 0;
            for (&e, &w) in event.iter().zip(weights.iter()) {
                if e && w > 0.0 {
                    total = total.saturating_add(w.round() as u64);
                }
            }
            usize::try_from(total).unwrap_or(usize::MAX)
        } else {
            active_event_rows
        };

        let x_mean = weighted_col_means(x, &weights)?;
        let mut x_centered_rm = vec![0.0_f64; n * p];
        for i in 0..n {
            if weights[i] > 0.0 {
                let row_off = i * p;
                for (j, &mj) in x_mean.iter().enumerate() {
                    x_centered_rm[row_off + j] = x[(i, j)] - mj;
                }
            }
        }
        let col_scales = if config.penalizer == 0.0 {
            compute_active_col_scales(&x_centered_rm, n, p, &weights)?
        } else {
            vec![1.0_f64; p]
        };
        if config.penalizer == 0.0 {
            for (i, &wi) in weights.iter().enumerate() {
                if wi > 0.0 {
                    let row_off = i * p;
                    for (j, &sj) in col_scales.iter().enumerate() {
                        x_centered_rm[row_off + j] /= sj;
                    }
                }
            }
        }
        let x_mean_eq: Vec<f64> = x_mean
            .iter()
            .zip(col_scales.iter())
            .map(|(&m, &s)| m / s)
            .collect();

        let mut strata_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        match config.strata.as_deref() {
            Some(s_ids) => {
                for (i, &sid) in s_ids.iter().enumerate() {
                    if weights[i] > 0.0 {
                        strata_map.entry(sid).or_default().push(i);
                    }
                }
            }
            None => {
                strata_map.insert(0, (0..n).filter(|&i| weights[i] > 0.0).collect());
            }
        }

        let mut strata = Vec::with_capacity(strata_map.len());
        for (stratum_id, indices) in strata_map {
            let mut by_stop_desc = indices.clone();
            by_stop_desc.sort_by(|&a, &b| stop[b].total_cmp(&stop[a]));

            let mut by_start_desc = indices;
            by_start_desc.sort_by(|&a, &b| start[b].total_cmp(&start[a]));

            let mut event_blocks_desc: Vec<(f64, Vec<usize>)> = Vec::new();
            let mut pos = 0usize;
            while pos < by_stop_desc.len() {
                let t = stop[by_stop_desc[pos]];
                let mut evs = Vec::new();
                while pos < by_stop_desc.len() && stop[by_stop_desc[pos]] == t {
                    let idx = by_stop_desc[pos];
                    if event[idx] {
                        evs.push(idx);
                    }
                    pos += 1;
                }
                if !evs.is_empty() {
                    event_blocks_desc.push((t, evs));
                }
            }

            strata.push(AgStratum {
                stratum_id,
                by_stop_desc,
                by_start_desc,
                event_blocks_desc,
            });
        }

        let prep = AgPrepared {
            n,
            p,
            x_centered_rm,
            x_mean: x_mean_eq,
            start: start.to_vec(),
            stop: stop.to_vec(),
            events: event.to_vec(),
            weights,
            weight_kind,
            strata,
            tie_method: config.tie_method,
        };

        let newton = run_penalized_newton(
            p,
            config.penalizer,
            config.l1_ratio,
            config.max_iter,
            config.tol,
            |b, need_info| prep.eval_ll_grad_info(b, need_info),
        )?;

        let naive_vcov_eq = invert_penalized_cox_fisher(
            newton.info_null.as_ref(),
            newton.info_final.as_ref(),
            &newton.beta,
            config.penalizer,
            config.l1_ratio,
            "CoxTimeVarying::fit",
        )?;
        if !newton.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "CoxTimeVarying Newton-Raphson".to_owned(),
                iterations: newton.iterations,
                detail: format!(
                    "Andersen-Gill Newton-Raphson failed to converge within {} iterations",
                    config.max_iter
                ),
            });
        }
        let (baselines, mut score_res) = compute_ag_postfit(&prep, &newton.beta)?;

        let robust_vcov_eq = compute_lin_wei_vcov(
            naive_vcov_eq.as_ref(),
            score_res.as_ref(),
            &prep.weights,
            prep.weight_kind,
            cluster_slice,
        )?;
        let active_vcov_eq = if use_robust {
            robust_vcov_eq.clone()
        } else {
            naive_vcov_eq.clone()
        };

        let beta_orig: Vec<f64> = newton
            .beta
            .iter()
            .zip(col_scales.iter())
            .map(|(&b, &sj)| b / sj)
            .collect();
        let mut naive_vcov = Mat::from_fn(p, p, |a, b| {
            (naive_vcov_eq[(a, b)] / col_scales[a]) / col_scales[b]
        });
        symmetrize(&mut naive_vcov)?;
        let mut robust_vcov = Mat::from_fn(p, p, |a, b| {
            (robust_vcov_eq[(a, b)] / col_scales[a]) / col_scales[b]
        });
        symmetrize(&mut robust_vcov)?;
        let active_vcov = if use_robust {
            robust_vcov.clone()
        } else {
            naive_vcov.clone()
        };
        for i in 0..n {
            for (j, &sj) in col_scales.iter().enumerate() {
                score_res[(i, j)] *= sj;
            }
        }

        let std_errors = std_errors_from_vcov(active_vcov.as_ref());
        let (z_values, p_values, conf_int) =
            build_wald_inference(&beta_orig, &std_errors, config.alpha)?;
        let hazard_ratios: Vec<f64> = beta_orig.iter().map(|&b| b.exp()).collect();

        let df_p = p as f64;
        let (lr_test, score_test) = if weight_kind == WeightKind::Sampling {
            (
                HypothesisTest {
                    test_name:
                        "Andersen-Gill Pseudo-Likelihood-Ratio (omitted: not chi2-calibrated under sampling weights)"
                            .to_owned(),
                    statistic: f64::NAN,
                    p_value: f64::NAN,
                    df: None,
                    alternative: Alternative::TwoSided,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                },
                HypothesisTest {
                    test_name:
                        "Andersen-Gill Score test (omitted: not chi2-calibrated under sampling weights)"
                            .to_owned(),
                    statistic: f64::NAN,
                    p_value: f64::NAN,
                    df: None,
                    alternative: Alternative::TwoSided,
                    estimate: None,
                    null_value: Some(0.0),
                    conf_int: None,
                },
            )
        } else {
            let lr_stat = (2.0 * (newton.ll_unpen - newton.ll_null)).max(0.0);
            let lr = HypothesisTest {
                test_name: "Andersen-Gill Likelihood-Ratio test".to_owned(),
                statistic: lr_stat,
                p_value: chisq_sf(lr_stat, df_p)?,
                df: Some(df_p),
                alternative: Alternative::TwoSided,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            };
            let score_stat = match invert_info_matrix(newton.info_null.as_ref()) {
                Ok((i0_inv, _)) => quad_form(&newton.grad_null, i0_inv.as_ref())?.max(0.0),
                Err(_) => 0.0,
            };
            let score = HypothesisTest {
                test_name: "Andersen-Gill Score test".to_owned(),
                statistic: score_stat,
                p_value: chisq_sf(score_stat, df_p)?,
                df: Some(df_p),
                alternative: Alternative::TwoSided,
                estimate: None,
                null_value: Some(0.0),
                conf_int: None,
            };
            (lr, score)
        };
        let wald_stat = match invert_info_matrix(active_vcov_eq.as_ref()) {
            Ok((v_inv, _)) => quad_form(&newton.beta, v_inv.as_ref())?.max(0.0),
            Err(_) => 0.0,
        };
        let wald_test = HypothesisTest {
            test_name: "Andersen-Gill Wald test".to_owned(),
            statistic: wald_stat,
            p_value: chisq_sf(wald_stat, df_p)?,
            df: Some(df_p),
            alternative: Alternative::TwoSided,
            estimate: None,
            null_value: Some(0.0),
            conf_int: None,
        };

        let n_subjects = match cluster_slice {
            Some(ids) => {
                let mut uniq: Vec<usize> = (0..n)
                    .filter(|&i| prep.weights[i] > 0.0)
                    .map(|i| ids[i])
                    .collect();
                uniq.sort_unstable();
                uniq.dedup();
                uniq.len()
            }
            None => prep_w.n_active,
        };

        Ok(CoxTimeVaryingFit {
            coefficients: beta_orig,
            hazard_ratios,
            vcov: active_vcov,
            naive_vcov,
            robust_vcov,
            std_errors,
            z_values,
            p_values,
            conf_int,
            log_partial_likelihood: newton.ll_unpen,
            null_log_partial_likelihood: newton.ll_null,
            lr_test,
            wald_test,
            score_test,
            baseline_hazards: baselines,
            score_residuals: score_res,
            x_mean,
            col_names,
            n_intervals: n,
            n_subjects,
            n_events,
            weight_kind,
            n_obs_raw,
            n_active: prep_w.n_active,
            n_eff: prep_w.n_eff,
            converged: newton.converged,
            iterations: newton.iterations,
            alpha: config.alpha,
        })
    }

    /// Fit an unpenalized Andersen–Gill counting-process `(start, stop, event)` Cox model
    /// (`Efron` or `Breslow` ties), aggregate weighted episode Lin–Wei score residuals onto
    /// unique subject rows in `rows` via `subject_unit_ids`, and return composable [`Estimate`]
    /// handles (log-hazard-ratio scale) for all $p$ covariates sharing one [`StageIdentity`].
    ///
    /// Under `InferenceVcov::Hc0`, the subject-aggregated contributions reproduce subject-clustered
    /// Andersen–Gill robust SEs (`R survival::coxph(..., cluster = id)`); under `InferenceVcov::Cr0`
    /// on a higher-level clustered `Sample` (e.g., clinics/hospitals), they yield multi-level
    /// clinic-clustered inference.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any `subject_unit_ids[m]` is absent from `rows`,
    /// if any episode violates `start < stop`, or if any subject has overlapping positive-weight
    /// intervals (`prev_stop > next_start`); [`SoError::UnsupportedOperation`] if
    /// `config.tie_method == TieMethod::Exact` or `config.penalizer > 0.0`;
    /// [`SoError::ConvergenceFailure`] on Newton non-convergence; [`SoError::SingularMatrix`]
    /// on collinear covariates; or [`SoError::NumericalInstability`] on monotone separation.
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical Andersen-Gill counting-process composable inference signature"
    )]
    pub fn estimate_all(
        rows: &Rows,
        x: MatRef<'_, f64>,
        start: &[f64],
        stop: &[f64],
        event: &[bool],
        subject_unit_ids: &[i64],
        config: &CoxConfig,
    ) -> SoResult<Vec<Estimate>> {
        config
            .missing
            .validate_for_estimation("CoxTimeVarying::estimate_all")?;
        let m = x.nrows();
        let p = x.ncols();
        if m < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CoxTimeVarying::estimate_all".to_owned(),
                required: 2,
                actual: m,
            });
        }
        if p == 0 {
            return Err(SoError::InvalidInput(
                "CoxTimeVarying::estimate_all requires at least one covariate column".to_owned(),
            ));
        }
        if start.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "CoxTimeVarying::estimate_all start".to_owned(),
                expected: m,
                actual: start.len(),
            });
        }
        if stop.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "CoxTimeVarying::estimate_all stop".to_owned(),
                expected: m,
                actual: stop.len(),
            });
        }
        if event.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "CoxTimeVarying::estimate_all event".to_owned(),
                expected: m,
                actual: event.len(),
            });
        }
        if subject_unit_ids.len() != m {
            return Err(SoError::DimensionMismatch {
                context: "CoxTimeVarying::estimate_all subject_unit_ids".to_owned(),
                expected: m,
                actual: subject_unit_ids.len(),
            });
        }
        config.validate_aux_lengths(m)?;
        let subject_local_ids = rows.map_unit_ids_to_local(subject_unit_ids)?;

        if config.missing == MissingPolicy::Omit {
            let x_cols: Vec<Vec<f64>> = (0..p)
                .map(|j| (0..m).map(|i| x[(i, j)]).collect())
                .collect();
            let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(p + 3);
            scan_cols.push(("start", start));
            scan_cols.push(("stop", stop));
            for col in &x_cols {
                scan_cols.push(("x", col.as_slice()));
            }
            if let Some(w_raw) = config.weights.as_slice() {
                scan_cols.push(("weights", w_raw));
            }
            let kept_rows = config.missing.listwise_kept_rows(m, &scan_cols)?;
            let cfg_sub = subset_cox_config(config, &kept_rows, m)?;
            if kept_rows.len() == m {
                return Self::estimate_all(rows, x, start, stop, event, subject_unit_ids, &cfg_sub);
            }
            let m_ret = kept_rows.len();
            let x_sub = Mat::from_fn(m_ret, p, |r, j| x[(kept_rows[r], j)]);
            let start_sub: Vec<f64> = kept_rows.iter().map(|&i| start[i]).collect();
            let stop_sub: Vec<f64> = kept_rows.iter().map(|&i| stop[i]).collect();
            let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| event[i]).collect();
            let subj_sub: Vec<i64> = kept_rows.iter().map(|&i| subject_unit_ids[i]).collect();
            return Self::estimate_all(
                rows,
                x_sub.as_ref(),
                &start_sub,
                &stop_sub,
                &ev_sub,
                &subj_sub,
                &cfg_sub,
            );
        }

        validate_finite_mat("x", x)?;
        validate_finite_slice("start", start)?;
        validate_finite_slice("stop", stop)?;
        for i in 0..m {
            if start[i] >= stop[i] {
                return Err(SoError::InvalidInput(format!(
                    "interval {i} must satisfy start < stop, got ({}, {})",
                    start[i], stop[i]
                )));
            }
        }
        let eff_cfg = prepare_estimate_cox_config(m, config, "CoxTimeVarying::estimate_all")?;
        let prep_w = prepare_typed_weights(&eff_cfg.weights, m)?;
        let weights = prep_w.values;
        let weight_kind = prep_w.kind;

        // Validate non-overlapping positive-weight episodes per (subject, stratum) and collect active subjects.
        let mut subj_stratum_intervals: BTreeMap<(usize, usize), Vec<(f64, f64)>> = BTreeMap::new();
        let mut active_subject_set: BTreeSet<usize> = BTreeSet::new();
        let mut n_active_events = 0usize;
        for i in 0..m {
            if weights[i] > 0.0 {
                let sid = eff_cfg.strata.as_deref().map_or(0usize, |s| s[i]);
                let subj_loc = subject_local_ids[i];
                active_subject_set.insert(subj_loc);
                subj_stratum_intervals
                    .entry((subj_loc, sid))
                    .or_default()
                    .push((start[i], stop[i]));
                if event[i] {
                    n_active_events += 1;
                }
            }
        }
        if n_active_events == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CoxTimeVarying::estimate_all active uncensored events".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        for ((subj_loc, sid), mut spans) in subj_stratum_intervals {
            spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
            for pair in spans.windows(2) {
                if pair[0].1 > pair[1].0 {
                    return Err(SoError::InvalidInput(format!(
                        "CoxTimeVarying::estimate_all: subject at local index {subj_loc} (stratum {sid}) has overlapping episodes ({}, {}] and ({}, {}]",
                        pair[0].0, pair[0].1, pair[1].0, pair[1].1
                    )));
                }
            }
        }
        let active_subjects: Vec<usize> = active_subject_set.into_iter().collect();
        if active_subjects.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CoxTimeVarying::estimate_all active positive-weight subjects".to_owned(),
                required: 2,
                actual: active_subjects.len(),
            });
        }
        let active_subject_rows = rows.select_local_indices(&active_subjects)?;

        let col_names = resolve_col_names(p, eff_cfg.col_names.as_deref())?;

        let x_mean = weighted_col_means(x, &weights)?;
        let mut x_centered_rm = vec![0.0_f64; m * p];
        for i in 0..m {
            if weights[i] > 0.0 {
                let row_off = i * p;
                for (j, &mj) in x_mean.iter().enumerate() {
                    x_centered_rm[row_off + j] = x[(i, j)] - mj;
                }
            }
        }
        let col_scales = compute_active_col_scales(&x_centered_rm, m, p, &weights)?;
        for (i, &wi) in weights.iter().enumerate() {
            if wi > 0.0 {
                let row_off = i * p;
                for (j, &sj) in col_scales.iter().enumerate() {
                    x_centered_rm[row_off + j] /= sj;
                }
            }
        }
        let x_mean_eq: Vec<f64> = x_mean
            .iter()
            .zip(col_scales.iter())
            .map(|(&mv, &s)| mv / s)
            .collect();

        let mut strata_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        match eff_cfg.strata.as_deref() {
            Some(s_ids) => {
                for (i, &sid) in s_ids.iter().enumerate() {
                    if weights[i] > 0.0 {
                        strata_map.entry(sid).or_default().push(i);
                    }
                }
            }
            None => {
                strata_map.insert(0, (0..m).filter(|&i| weights[i] > 0.0).collect());
            }
        }

        let mut strata = Vec::with_capacity(strata_map.len());
        for (stratum_id, indices) in strata_map {
            let mut by_stop_desc = indices.clone();
            by_stop_desc.sort_by(|&a, &b| stop[b].total_cmp(&stop[a]));

            let mut by_start_desc = indices;
            by_start_desc.sort_by(|&a, &b| start[b].total_cmp(&start[a]));

            let mut event_blocks_desc: Vec<(f64, Vec<usize>)> = Vec::new();
            let mut pos = 0usize;
            while pos < by_stop_desc.len() {
                let t = stop[by_stop_desc[pos]];
                let mut evs = Vec::new();
                while pos < by_stop_desc.len() && stop[by_stop_desc[pos]] == t {
                    let idx = by_stop_desc[pos];
                    if event[idx] {
                        evs.push(idx);
                    }
                    pos += 1;
                }
                if !evs.is_empty() {
                    event_blocks_desc.push((t, evs));
                }
            }

            strata.push(AgStratum {
                stratum_id,
                by_stop_desc,
                by_start_desc,
                event_blocks_desc,
            });
        }

        let prep = AgPrepared {
            n: m,
            p,
            x_centered_rm,
            x_mean: x_mean_eq,
            start: start.to_vec(),
            stop: stop.to_vec(),
            events: event.to_vec(),
            weights,
            weight_kind,
            strata,
            tie_method: eff_cfg.tie_method,
        };

        let newton = run_penalized_newton(
            p,
            0.0,
            0.0,
            eff_cfg.max_iter,
            eff_cfg.tol,
            |b, need_info| prep.eval_ll_grad_info(b, need_info),
        )?;
        let fisher = validate_and_factor_cox_fisher(
            newton.info_null.as_ref(),
            newton.info_final.as_ref(),
            "CoxTimeVarying::estimate_all",
        )?;
        if !newton.converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "Cox partial-likelihood Newton-Raphson".to_owned(),
                iterations: newton.iterations,
                detail: format!(
                    "Andersen-Gill Newton-Raphson failed to converge within {} iterations",
                    eff_cfg.max_iter
                ),
            });
        }

        let (_, score_res_eq) = compute_ag_postfit(&prep, &newton.beta)?;
        let beta_orig: Vec<f64> = newton
            .beta
            .iter()
            .zip(col_scales.iter())
            .map(|(&b, &sj)| b / sj)
            .collect();

        // Aggregate weighted episode score residuals per active subject with exact-replay
        // grouped summation and solve all dfbeta contributions in one batched Cholesky solve.
        let n_active_subj = active_subjects.len();
        let mut local_to_active_pos: BTreeMap<usize, usize> = BTreeMap::new();
        for (pos, &subj_loc) in active_subjects.iter().enumerate() {
            local_to_active_pos.insert(subj_loc, pos);
        }
        let mut active_eps: Vec<(usize, usize)> = Vec::new();
        for i in 0..m {
            if prep.weights[i] > 0.0
                && let Some(&pos) = local_to_active_pos.get(&subject_local_ids[i])
            {
                active_eps.push((i, pos));
            }
        }
        let ep_w_scores = Mat::from_fn(active_eps.len(), p, |r, j| {
            let (ep_i, _) = active_eps[r];
            prep.weights[ep_i] * score_res_eq[(ep_i, j)]
        });
        let ep_codes: Vec<usize> = active_eps.iter().map(|&(_, pos)| pos).collect();
        let subj_scores = group_sum_rows_coded(ep_w_scores.as_ref(), &ep_codes, n_active_subj)?;
        let c_mat = fisher.solve_mat(subj_scores.as_ref().transpose())?;

        let mut c_cols = vec![vec![0.0_f64; n_active_subj]; p];
        for j in 0..p {
            let sj = col_scales[j];
            for pos in 0..n_active_subj {
                let cij = c_mat[(j, pos)] / sj;
                if !cij.is_finite() {
                    return Err(SoError::NumericalInstability(format!(
                        "CoxTimeVarying::estimate_all: non-finite signed contribution at subject {pos}, covariate {j}"
                    )));
                }
                c_cols[j][pos] = cij;
            }
        }

        // LOCO CR0 identifiability check mapped from active subjects onto episode rows.
        let mut ep_clusters: Vec<Option<usize>> = vec![None; m];
        if let Some(code_iter) = active_subject_rows.cluster_codes() {
            let subj_codes: Vec<usize> = code_iter.collect();
            for i in 0..m {
                if prep.weights[i] > 0.0
                    && let Some(&pos) = local_to_active_pos.get(&subject_local_ids[i])
                {
                    ep_clusters[i] = Some(subj_codes[pos]);
                }
            }
        }
        let cr0_restrictions = check_cox_loco_cr0(
            &active_subject_rows,
            &ep_clusters,
            &prep.weights,
            &prep.events,
            newton.info_null.as_ref(),
            "CoxTimeVarying::estimate_all",
            |row_local_cl, g_active| {
                let info_breslow = if eff_cfg.tie_method == TieMethod::Breslow {
                    newton.info_null.clone()
                } else {
                    let none_excl = vec![false; m];
                    prep.eval_null_info_with_method(&none_excl, TieMethod::Breslow)?
                        .1
                };
                prep.compute_breslow_cluster_bounds(
                    row_local_cl,
                    g_active,
                    info_breslow.as_ref(),
                    "CoxTimeVarying::estimate_all",
                )
            },
            |excluded| prep.eval_null_info_excluding(excluded),
        )?;

        let (checks, assumptions) = cox_evidence_disclosures(
            "CoxTimeVarying",
            eff_cfg.tie_method,
            newton.iterations,
            fisher.min_rel_eig,
            n_active_events,
            n_active_subj,
            Some(m),
        );
        let stage = StageIdentity::new();
        let mut out = Vec::with_capacity(p);
        for j in 0..p {
            let mut est = Estimate::from_stage_contributions_two_part(
                &active_subject_rows,
                &stage,
                "cox_time_varying",
                beta_orig[j],
                0.0,
                0.0,
                &c_cols[j],
                format!("cox_time_varying[{}]", col_names[j]),
            )?;
            if let Some(ref reason) = cr0_restrictions[j] {
                est = est.with_cr0_restriction(reason.clone(), 1)?;
            }
            est = est.with_evidence_disclosures(checks.clone(), assumptions.clone())?;
            out.push(est);
        }
        Ok(out)
    }

    /// Fit an unpenalized Andersen–Gill counting-process Cox model aggregated onto `rows` via
    /// `subject_unit_ids` and extract the composable [`Estimate`] (log-hazard-ratio scale) for
    /// `target_col` (`0..x.ncols()`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `target_col >= x.ncols()`, or any error from
    /// [`CoxTimeVarying::estimate_all`].
    #[allow(
        clippy::too_many_arguments,
        reason = "Canonical Andersen-Gill counting-process composable inference signature"
    )]
    pub fn estimate(
        rows: &Rows,
        x: MatRef<'_, f64>,
        start: &[f64],
        stop: &[f64],
        event: &[bool],
        subject_unit_ids: &[i64],
        target_col: usize,
        config: &CoxConfig,
    ) -> SoResult<Estimate> {
        if target_col >= x.ncols() {
            return Err(SoError::InvalidInput(format!(
                "CoxTimeVarying::estimate: target_col {target_col} out of bounds for {} covariate(s)",
                x.ncols()
            )));
        }
        let mut all = Self::estimate_all(rows, x, start, stop, event, subject_unit_ids, config)?;
        Ok(all.swap_remove(target_col))
    }
}

#[cfg(test)]
#[allow(
    clippy::panic_in_result_fn,
    reason = "unit tests use assert! macros inside SoResult<()> test harnesses"
)]
mod schoenfeld_tests {
    use super::*;

    #[test]
    fn efron_freq_moments_o1_matches_direct_loop_to_1e13() -> SoResult<()> {
        let m_cases = [1025_u64, 4096_u64, 10_000_u64];
        let b = 2.75_f64;
        let ratios = [0.0, 1e-8, 0.1, 1.0, 1.999, 2.0, 2.001, 10.0, 1e4, 1e8];
        for &m in &m_cases {
            let mf = m as f64;
            for &r in &ratios {
                let a = r * b;
                let mom = efron_freq_moments(a, b, m)?;

                // Direct M-step reference summation via compensated Neumaier sum.
                let mut d_j0 = so_special::NeumaierSum::new();
                let mut d_j1 = so_special::NeumaierSum::new();
                let mut d_k1 = so_special::NeumaierSum::new();
                let mut d_j2 = so_special::NeumaierSum::new();
                let mut d_k2 = so_special::NeumaierSum::new();
                let mut d_l2 = so_special::NeumaierSum::new();
                for k in 1..=m {
                    let frac = (k as f64) / mf;
                    let ak = a + frac * b;
                    let inv = 1.0 / ak;
                    let inv2 = inv * inv;
                    d_j0.add(ak.ln());
                    d_j1.add(inv);
                    d_k1.add(frac * inv);
                    d_j2.add(inv2);
                    d_k2.add(frac * inv2);
                    d_l2.add(frac * frac * inv2);
                }

                let checks = [
                    ("j0", mom.j0, d_j0.sum()),
                    ("j1", mom.j1, d_j1.sum()),
                    ("k1", mom.k1, d_k1.sum()),
                    ("j2", mom.j2, d_j2.sum()),
                    ("k2", mom.k2, d_k2.sum()),
                    ("l2", mom.l2, d_l2.sum()),
                ];
                for (name, got, expected) in checks {
                    let denom = expected.abs().max(1.0);
                    let rel = (got - expected).abs() / denom;
                    assert!(
                        rel < 1e-13,
                        "efron_freq_moments {name} mismatch at m={m}, a/b={r:e}: got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn batched_schoenfeld_scaling_preserves_event_order_and_checks_affine_overflow() -> SoResult<()>
    {
        let post = CoxPostFit {
            baselines: vec![],
            martingale: vec![],
            deviance: vec![],
            score_res: Mat::zeros(0, 0),
            schoenfeld_times: vec![1., 2., 3.],
            schoenfeld_weights: vec![1., 1., 1.],
            schoenfeld_res: Mat::from_fn(3, 2, |i, j| [[1., -2.], [0., 3.], [-1., 1.]][i][j]),
            eta: vec![],
        };
        let cov = Mat::from_fn(2, 2, |i, j| [[2., 1.], [1., 4.]][i][j]);
        let result = post.scaled_schoenfeld(&[1., 2.], cov.as_ref(), 3.0)?;
        for (i, row) in [[1., -19.], [10., 38.], [-2., 11.]].iter().enumerate() {
            assert_eq!([result[(i, 0)], result[(i, 1)]], *row);
        }
        let huge = Mat::from_fn(2, 2, |i, j| if i == j { f64::MAX / 4. } else { 0. });
        assert!(
            matches!(post.scaled_schoenfeld(&[0., 0.], huge.as_ref(), 3.0),
            Err(SoError::NumericalInstability(detail)) if detail.contains("Schoenfeld"))
        );
        Ok(())
    }

    #[test]
    fn cox_breslow_cluster_bounds_pow2_scale_invariant_and_dense_parity() -> SoResult<()> {
        let n = 12;
        let p = 3;
        let x_raw: Vec<f64> = (0..n)
            .flat_map(|i| {
                let t = i as f64;
                [t * 0.3 - 1.5, (t * 0.7).sin(), ((i % 4) as f64) - 1.2]
            })
            .collect();
        let x = so_linalg::mat_from_row_major(&x_raw, n, p)?;
        let durations: Vec<f64> = (1..=n).map(|k| k as f64 * 0.5).collect();
        let events: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
        let row_local_cl: Vec<Option<usize>> = (0..n).map(|i| Some(i % 4)).collect();
        let cfg = CoxConfig {
            tie_method: TieMethod::Breslow,
            ..CoxConfig::default()
        };

        let prep = CoxPrepared::from_inputs(x.as_ref(), &durations, &events, &cfg)?;
        let none_excl = vec![false; n];
        let (_, info0) = prep.eval_null_info_with_method(&none_excl, TieMethod::Breslow)?;
        let bounds_ref =
            prep.compute_breslow_cluster_bounds(&row_local_cl, 4, info0.as_ref(), "test_bounds")?;

        // Verify parity against dense Cholesky inverse whitening z_i = L^{-1} x_i.
        let chol = so_linalg::CholeskySolver::factor(info0.as_ref())?;
        let l_inv = chol.solve_lower_mat(Mat::<f64>::identity(p, p).as_ref())?;
        let z_non_mat = whiten_rows_with_eq_chol(
            &prep.x_centered_rm,
            &prep.weights,
            n,
            p,
            info0.as_ref(),
            "test_dense_parity",
        )?;
        for i in 0..n {
            let xi = prep.row(i);
            let zi_dense = mat_vec_mul(l_inv.as_ref(), xi)?;
            for a in 0..p {
                let diff = (z_non_mat[i * p + a] - zi_dense[a]).abs();
                let scale = zi_dense[a].abs().max(1.0);
                assert!(
                    diff <= 1e-13 * scale,
                    "row {i} col {a} diff={diff:.3e} exceeds 1e-13 * {scale:.3e}"
                );
            }
        }

        // Direct EquilibratedCholesky pow2 scaling test (no pre-equilibration):
        // X_{.,j} -> 2^{+/-200} X_{.,j} => I0 -> S I0 S (diagonals span 2^{-400}..2^{400}).
        let s_pow2 = [2.0_f64.powi(200), 2.0_f64.powi(-200), 2.0_f64.powi(100)];
        let mut x_rm_direct = prep.x_centered_rm.clone();
        for i in 0..n {
            for j in 0..p {
                x_rm_direct[i * p + j] *= s_pow2[j];
            }
        }
        let info0_direct = Mat::from_fn(p, p, |a, b| info0[(a, b)] * s_pow2[a] * s_pow2[b]);
        let z_direct_s = whiten_rows_with_eq_chol(
            &x_rm_direct,
            &prep.weights,
            n,
            p,
            info0_direct.as_ref(),
            "test_direct_pow2",
        )?;
        for i in 0..n {
            let norm_ref = l2_norm(&z_non_mat[i * p..(i + 1) * p]);
            let norm_s = l2_norm(&z_direct_s[i * p..(i + 1) * p]);
            let rel = (norm_s - norm_ref).abs() / norm_ref.max(1.0);
            assert!(
                rel <= 1e-12,
                "row {i} direct pow2 whitened norm mismatch: ref={norm_ref} scaled={norm_s} rel={rel:.3e}"
            );
        }

        // End-to-end CoxPrepared covariate pow2 scaling invariance X_{.,j} -> 2^{+/-200} X_{.,j}.
        let x_scaled = Mat::from_fn(n, p, |i, j| x[(i, j)] * s_pow2[j]);
        let prep_s = CoxPrepared::from_inputs(x_scaled.as_ref(), &durations, &events, &cfg)?;
        let (_, info0_s) = prep_s.eval_null_info_with_method(&none_excl, TieMethod::Breslow)?;
        let bounds_s = prep_s.compute_breslow_cluster_bounds(
            &row_local_cl,
            4,
            info0_s.as_ref(),
            "test_bounds_scaled",
        )?;
        for g in 0..4 {
            let rel = (bounds_s[g] - bounds_ref[g]).abs() / bounds_ref[g].abs().max(1.0);
            assert!(
                rel <= 1e-12,
                "cluster {g} pow2-scaled bound mismatch: ref={} scaled={} rel={rel:.3e}",
                bounds_ref[g],
                bounds_s[g]
            );
        }
        Ok(())
    }

    #[test]
    fn cox_collinear_breslow_null_fisher_returns_singular_matrix() -> SoResult<()> {
        let p = 3;
        // Rank-2 SPD-boundary matrix with lmin <= p * 1e-12 * lmax (exact collinearity).
        let info_collinear = so_linalg::mat_from_row_major(
            &[1.0, 1.0, 0.2, 1.0, 1.0 + 1e-14, 0.2, 0.2, 0.2, 0.5],
            p,
            p,
        )?;
        let x_rm = [1.0, 2.0, 3.0];
        let w = [1.0];
        let res =
            whiten_rows_with_eq_chol(&x_rm, &w, 1, p, info_collinear.as_ref(), "test_collinear");
        assert!(
            matches!(res, Err(SoError::SingularMatrix(_))),
            "expected SingularMatrix on collinear Breslow null Fisher, got {res:?}"
        );
        Ok(())
    }

    #[test]
    fn cox_extreme_weights_subnormal_equilibration_and_score_quad_form_regression() -> SoResult<()>
    {
        // Finding #7a: tiny weights 1e-170 * tiny x 1e-160 and huge weights 1e200 * huge x 1e150.
        let x_tiny = so_linalg::mat_from_row_major(&[1e-160, 2e-160, 3e-160, 4e-160], 4, 1)?;
        let w_tiny = [1e-170_f64; 4];
        let m_tiny = weighted_col_means(x_tiny.as_ref(), &w_tiny)?;
        assert!(
            (m_tiny[0] - 2.5e-160).abs() <= 1e-15 * 2.5e-160,
            "expected exact weighted mean 2.5e-160, got {:e}",
            m_tiny[0]
        );
        let x_tiny_c = [-1.5e-160, -0.5e-160, 0.5e-160, 1.5e-160];
        let s_tiny = compute_centered_col_scales(&x_tiny_c, 4, 1, Some(&w_tiny))?;
        assert!(s_tiny[0].is_finite() && s_tiny[0] > 0.0);

        let x_huge = so_linalg::mat_from_row_major(&[1e150, 2e150, 3e150, 4e150], 4, 1)?;
        let w_huge = [1e200_f64; 4];
        let m_huge = weighted_col_means(x_huge.as_ref(), &w_huge)?;
        assert!(
            (m_huge[0] - 2.5e150).abs() <= 1e-15 * 2.5e150,
            "expected exact weighted mean 2.5e150, got {:e}",
            m_huge[0]
        );
        let x_huge_c = [-1.5e150, -0.5e150, 0.5e150, 1.5e150];
        let s_huge = compute_centered_col_scales(&x_huge_c, 4, 1, Some(&w_huge))?;
        assert!(s_huge[0].is_finite() && s_huge[0] > 0.0);

        // Finding #7b: subnormal design matrix equilibration never produces NaN/Inf.
        let x_sub = so_linalg::mat_from_row_major(&[-1e-310, 0.0, 1e-310, 2e-310], 4, 1)?;
        for center in [true, false] {
            let (x_eq, centers, scales) = crate::utils::equilibrate_design(x_sub.as_ref(), center)?;
            assert!(scales[0] >= f64::MIN_POSITIVE && (1.0 / scales[0]).is_finite());
            assert!(centers[0].is_finite());
            for i in 0..4 {
                assert!(
                    x_eq[(i, 0)].is_finite(),
                    "subnormal equilibrate_design produced non-finite entry at row {i}"
                );
            }
        }

        // Finding #7c: Cox score test quad_form underflow maps to exact 0.0 (p_value = 1.0).
        let x_sf = so_linalg::mat_from_row_major(&[1e-170, 1.0, -1.0, -1e-170], 4, 1)?;
        let durations = [1.0, 2.0, 3.0, 4.0];
        let events = [true, false, false, false];
        let fit = CoxPhModel::fit(x_sf.as_ref(), &durations, &events, &CoxConfig::default())?;
        assert_eq!(fit.score_test.statistic, 0.0);
        assert_eq!(fit.score_test.p_value, 1.0);

        // Proactive safe_gram_xtx check on mixed subnormal/normal score matrix.
        let m_mix = so_linalg::mat_from_row_major(&[1e-200, 1.0, -1e-200, -1.0], 2, 2)?;
        let g_mix = safe_gram_xtx(m_mix.as_ref())?;
        assert_eq!(g_mix[(0, 0)], 0.0);
        assert!((g_mix[(1, 1)] - 2.0).abs() <= 1e-15);
        assert!((g_mix[(0, 1)] - 2e-200).abs() <= 1e-214);

        // Regression (#113/#115): negative cancellation diagonal in solve_damped_spd returns a
        // zero step (never SingularMatrix), allowing 1D monotone separation in CoxPhModel::fit
        // to exit Newton and report NumericalInstability via validate_and_factor_cox_fisher.
        let neg_info = so_linalg::mat_from_row_major(&[-1e-17], 1, 1)?;
        assert_eq!(solve_damped_spd(neg_info.as_ref(), &[1.0])?, vec![0.0]);
        let n_sep = 24;
        let x_sep = Mat::from_fn(n_sep, 1, |i, _| (i as f64 - 12.0) / 5.0);
        let d_sep: Vec<f64> = (1..=n_sep).map(|k| k as f64).collect();
        let e_sep = vec![true; n_sep];
        let sep_res = CoxPhModel::fit(x_sep.as_ref(), &d_sep, &e_sep, &CoxConfig::default());
        assert!(
            matches!(sep_res, Err(SoError::NumericalInstability(_))),
            "expected NumericalInstability on 1D monotone separation, got {sep_res:?}"
        );
        Ok(())
    }

    #[test]
    fn ag_efron_subtraction_free_sweep_eliminates_phantom_gradient() -> SoResult<()> {
        // S3 counterexample: interval 0 is (10, 15], w=1, x=1.3; intervals 1 & 2 are (0, 10],
        // w=5e13 each, x=-0.4 and x=0.6. At beta=0, exact Efron gradient is 0.0 (not +0.118).
        let x_raw = [1.3_f64, -0.4, 0.6];
        let start = [10.0_f64, 0.0, 0.0];
        let stop = [15.0_f64, 10.0, 10.0];
        let events = [true, true, true];
        let weights = [1.0_f64, 5e13, 5e13];
        let x = so_linalg::mat_from_row_major(&x_raw, 3, 1)?;
        let x_mean = weighted_col_means(x.as_ref(), &weights)?;
        let x_centered_rm: Vec<f64> = x_raw.iter().map(|&v| v - x_mean[0]).collect();

        let prep = AgPrepared {
            n: 3,
            p: 1,
            x_centered_rm,
            x_mean,
            start: start.to_vec(),
            stop: stop.to_vec(),
            events: events.to_vec(),
            weights: weights.to_vec(),
            weight_kind: WeightKind::Frequency,
            strata: vec![AgStratum {
                stratum_id: 0,
                by_stop_desc: vec![0, 1, 2],
                by_start_desc: vec![0, 1, 2],
                event_blocks_desc: vec![(15.0, vec![0]), (10.0, vec![1, 2])],
            }],
            tie_method: TieMethod::Efron,
        };
        let (_ll, grad, _info) = prep.eval_ll_grad_info(&[0.0], true)?;
        assert!(
            grad[0].abs() < 1e-12,
            "subtraction-free AG Efron gradient at beta=0 should be 0.0, got {:e}",
            grad[0]
        );

        // Also check when interval 0 remains in risk set (start=0.0, stop=15.0):
        // At t=10, s0 = 1.0, d0 = 1e14. Exact s1_non = 1.0 * (1.3 - x_mean) must retain full
        // precision with zero cancellation against 5e13 events!
        let mut prep_overlap = prep;
        prep_overlap.start[0] = 0.0;
        let (ll_ag, grad_ag, info_ag) = prep_overlap.eval_ll_grad_info(&[0.0], true)?;
        // Compare against CoxPrepared on identical right-censored data (start=0 everywhere).
        let cox_prep = CoxPrepared::from_inputs(
            x.as_ref(),
            &stop,
            &events,
            &CoxConfig::default()
                .with_tie_method(TieMethod::Efron)
                .with_weights(Weights::frequency(weights.to_vec())?)
                .with_penalizer(1.0, 0.0), // penalizer > 0 keeps col_scales = [1.0] for 1:1 raw-coord match
        )?;
        let (ll_cox, grad_cox, info_cox) = cox_prep.eval_ll_grad_info(&[0.0], true)?;
        assert!(
            (ll_ag - ll_cox).abs() <= 1e-12 * ll_cox.abs().max(1.0),
            "AG vs Cox LL mismatch: ag={ll_ag:.16e}, cox={ll_cox:.16e}"
        );
        assert!(
            (grad_ag[0] - grad_cox[0]).abs() <= 1e-12 * grad_cox[0].abs().max(1.0),
            "AG vs Cox grad mismatch: ag={:.16e}, cox={:.16e}",
            grad_ag[0],
            grad_cox[0]
        );
        assert!(
            (info_ag[(0, 0)] - info_cox[(0, 0)]).abs() <= 1e-12 * info_cox[(0, 0)].abs().max(1.0),
            "AG vs Cox info mismatch: ag={:.16e}, cox={:.16e}",
            info_ag[(0, 0)],
            info_cox[(0, 0)]
        );
        Ok(())
    }

    #[test]
    fn cox_tabular_fit_reports_active_clustered_vcov_kind() -> SoResult<()> {
        let durations = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
        let events = [true, true, false, true, true, true, false, true, true, true];
        let x_vals = [-0.8, 1.1, -0.3, 0.9, -1.2, 0.4, 1.3, -0.5, 0.6, -0.2];
        let x = Mat::from_fn(10, 1, |i, _| x_vals[i]);
        // 4 clusters (0,1,2,3), where cluster 3 has strictly zero weights -> 3 active clusters.
        let clusters = [0usize, 0, 1, 1, 1, 2, 2, 2, 3, 3];
        let weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let cfg = CoxConfig::default()
            .with_weights(Weights::analytic(weights.to_vec())?)
            .with_clusters(&clusters);
        let fit = CoxPhModel::fit(x.as_ref(), &durations, &events, &cfg)?;
        assert_eq!(fit.n_clusters, Some(3));
        assert_eq!(
            fit.vcov_kind(),
            VcovKind::Clustered {
                groups: 3,
                small_sample_correction: false,
            }
        );

        let fit_hc0 = CoxPhModel::fit(
            x.as_ref(),
            &durations,
            &events,
            &CoxConfig::default().with_robust(true),
        )?;
        assert_eq!(fit_hc0.n_clusters, None);
        assert_eq!(fit_hc0.vcov_kind(), VcovKind::HC0);
        Ok(())
    }
}
