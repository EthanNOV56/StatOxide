//! Classical observational causal inference estimators:
//! covariate balance diagnostics (SMD & variance ratios), Crump et al. (2009)
//! optimal overlap trimming, Abadie–Imbens (2006, 2011) bias-corrected nearest-$k$
//! matching with analytical SEs, Horvitz–Thompson & Hajek IPW, cross-fitted Doubly
//! Robust AIPW, and van der Laan & Rubin (2006) Targeted Maximum Likelihood Estimation (TMLE).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, SoRng, validate_finite_slice, validate_positive,
    validate_probability,
};
use so_learners::{ClassifierFactory, RegressorFactory};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec, gram_xtx,
    mat_vec_mul,
};

use crate::utils::{
    build_folds, cross_fit_classifier, cross_fit_subset_regressor, logit_clipped, mean_slice,
    normal_crit, normal_two_sided_p, sigmoid, subset_mat, subset_slice, validate_alpha,
    validate_binary_slice, validate_propensity_clip, validate_vec_len, validate_x_and_y,
};

/// Target population estimand for binary-treatment causal estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalEstimand {
    /// Average Treatment Effect $\mathbb{E}[Y(1) - Y(0)]$.
    #[default]
    Ate,
    /// Average Treatment Effect on the Treated $\mathbb{E}[Y(1) - Y(0) \mid D = 1]$.
    Att,
}

// ============================================================================
// 1. Covariate Balance & Crump Overlap Diagnostics
// ============================================================================

/// Covariate balance summary comparing treated ($D = 1$) and control ($D = 0$) groups.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CovariateBalance {
    /// Weighted mean per covariate among treated units.
    pub mean_treated: Vec<f64>,
    /// Weighted mean per covariate among control units.
    pub mean_control: Vec<f64>,
    /// Weighted variance per covariate among treated units.
    pub var_treated: Vec<f64>,
    /// Weighted variance per covariate among control units.
    pub var_control: Vec<f64>,
    /// Standardized Mean Difference (SMD) per covariate.
    pub smd: Vec<f64>,
    /// Treated-to-control variance ratio per covariate.
    pub variance_ratio: Vec<f64>,
    /// Maximum absolute SMD across all covariates ($\max_j |\mathrm{SMD}_j|$).
    pub max_abs_smd: f64,
}

fn weighted_mean_var(values: &[f64], weights: &[f64]) -> (f64, f64) {
    let w_sum: f64 = weights.iter().sum();
    if w_sum <= 0.0 || values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| w * v)
        .sum::<f64>()
        / w_sum;
    let sq_sum: f64 = values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| w * (v - mean).powi(2))
        .sum();
    let w2_sum: f64 = weights.iter().map(|&w| w * w).sum();
    let denom = w_sum - w2_sum / w_sum;
    let var = if denom > 1e-12 * w_sum {
        sq_sum / denom
    } else {
        sq_sum / w_sum
    };
    (mean, var.max(0.0))
}

/// Compute Standardized Mean Differences (SMD) and variance ratios across all columns of `x`,
/// either unweighted (`weights = None`) or under inverse-propensity/matching weights.
///
/// # Errors
///
/// Returns [`SoError`] on invalid dimensions, non-finite inputs, non-binary `treat`,
/// negative weights, or fewer than 2 treated or control units.
pub fn covariate_balance_smd(
    x: MatRef<'_, f64>,
    treat: &[f64],
    weights: Option<&[f64]>,
) -> SoResult<CovariateBalance> {
    let (n, p) = validate_x_and_y("covariate_balance_smd", x, treat)?;
    validate_binary_slice("covariate_balance_smd treat", treat)?;
    if let Some(w) = weights {
        validate_vec_len("covariate_balance_smd weights", w.len(), n)?;
        validate_finite_slice("covariate_balance_smd weights", w)?;
        for (idx, &wi) in w.iter().enumerate() {
            if wi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "covariate_balance_smd weights must be non-negative, got {wi} at index {idx}"
                )));
            }
        }
    }

    let mut t_idx = Vec::new();
    let mut c_idx = Vec::new();
    for (i, &d) in treat.iter().enumerate() {
        if d >= 0.5 {
            t_idx.push(i);
        } else {
            c_idx.push(i);
        }
    }
    if t_idx.len() < 2 || c_idx.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "covariate_balance_smd treated/control groups".to_owned(),
            required: 2,
            actual: t_idx.len().min(c_idx.len()),
        });
    }

    let w_t: Vec<f64> = t_idx
        .iter()
        .map(|&i| weights.map_or(1.0, |w| w[i]))
        .collect();
    let w_c: Vec<f64> = c_idx
        .iter()
        .map(|&i| weights.map_or(1.0, |w| w[i]))
        .collect();
    if w_t.iter().sum::<f64>() <= 0.0 || w_c.iter().sum::<f64>() <= 0.0 {
        return Err(SoError::InvalidInput(
            "covariate_balance_smd requires strictly positive weight sum in both arms".to_owned(),
        ));
    }

    let mut mean_treated = Vec::with_capacity(p);
    let mut mean_control = Vec::with_capacity(p);
    let mut var_treated = Vec::with_capacity(p);
    let mut var_control = Vec::with_capacity(p);
    let mut smd = Vec::with_capacity(p);
    let mut variance_ratio = Vec::with_capacity(p);
    let mut max_abs_smd = 0.0_f64;

    for j in 0..p {
        let xt: Vec<f64> = t_idx.iter().map(|&i| x[(i, j)]).collect();
        let xc: Vec<f64> = c_idx.iter().map(|&i| x[(i, j)]).collect();
        let (mt, vt) = weighted_mean_var(&xt, &w_t);
        let (mc, vc) = weighted_mean_var(&xc, &w_c);
        let pooled_sd = (0.5 * (vt + vc)).sqrt();
        let diff = mt - mc;
        let smd_j = if pooled_sd > 1e-15 {
            diff / pooled_sd
        } else if diff.abs() <= 1e-15 {
            0.0
        } else {
            f64::INFINITY * diff.signum()
        };
        let vr_j = if vc > 1e-15 {
            vt / vc
        } else if vt <= 1e-15 {
            1.0
        } else {
            f64::INFINITY
        };

        mean_treated.push(mt);
        mean_control.push(mc);
        var_treated.push(vt);
        var_control.push(vc);
        smd.push(smd_j);
        variance_ratio.push(vr_j);
        if smd_j.abs() > max_abs_smd {
            max_abs_smd = smd_j.abs();
        }
    }

    Ok(CovariateBalance {
        mean_treated,
        mean_control,
        var_treated,
        var_control,
        smd,
        variance_ratio,
        max_abs_smd,
    })
}

/// Result of Crump et al. (2009) or fixed-threshold propensity overlap trimming.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapMask {
    /// Boolean keep mask (`true` = observation retained inside overlap support `[threshold, 1 - threshold]`).
    pub mask: Vec<bool>,
    /// Applied symmetric trimming threshold $\alpha^* \in [0, 0.5)$.
    pub threshold: f64,
    /// Number of retained observations.
    pub n_kept: usize,
    /// Number of trimmed observations.
    pub n_trimmed: usize,
}

/// Compute an overlap retention mask $[\alpha^*, 1 - \alpha^*]$ over estimated propensity scores.
///
/// - When `trim_tol` is `Some(alpha)`, uses the caller-specified symmetric cutoff (e.g., `0.01`).
/// - When `trim_tol` is `None`, computes the exact Crump, Hotz, Imbens & Mitnik (2009,
///   *Biometrika*) variance-minimizing threshold $\alpha^*$ solving
///   $\gamma^* = 2\,\mathbb{E}\!\left[\frac{1}{e(1-e)} \;\middle|\; \frac{1}{e(1-e)} \le \gamma^*\right]$
///   with $\alpha^* = \frac{1}{2} - \sqrt{\frac{1}{4} - \frac{1}{\gamma^*}}$.
///
/// # Errors
///
/// Returns [`SoError`] on empty/non-finite probabilities outside `[0, 1]` or invalid `trim_tol`.
pub fn crump_overlap_mask(propensity: &[f64], trim_tol: Option<f64>) -> SoResult<OverlapMask> {
    if propensity.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "crump_overlap_mask".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    for &p in propensity {
        validate_probability("crump_overlap_mask propensity", p)?;
    }

    let threshold = match trim_tol {
        Some(tol) => {
            validate_propensity_clip("crump_overlap_mask", tol)?;
            tol
        }
        None => {
            let mut g_vals: Vec<f64> = propensity
                .iter()
                .map(|&p| {
                    let pc = p.clamp(1e-12, 1.0 - 1e-12);
                    1.0 / (pc * (1.0 - pc))
                })
                .collect();
            g_vals.sort_by(f64::total_cmp);
            let n = g_vals.len();
            let mean_all = g_vals.iter().sum::<f64>() / (n as f64);
            let max_g = g_vals[n - 1];
            if max_g <= 2.0 * mean_all {
                0.0
            } else {
                // Find largest prefix k where g_sorted[k - 1] <= 2 * mean(g_sorted[..k]).
                let mut prefix_sum = 0.0_f64;
                let mut gamma_star = 2.0 * g_vals[0];
                for (idx, &g) in g_vals.iter().enumerate() {
                    prefix_sum += g;
                    let cond_mean = prefix_sum / ((idx + 1) as f64);
                    if g <= 2.0 * cond_mean {
                        gamma_star = 2.0 * cond_mean;
                    }
                }
                let disc = (0.25 - 1.0 / gamma_star).max(0.0);
                (0.5 - disc.sqrt()).clamp(0.0, 0.499_999)
            }
        }
    };

    let mask: Vec<bool> = propensity
        .iter()
        .map(|&p| p >= threshold && p <= 1.0 - threshold)
        .collect();
    let n_kept = mask.iter().filter(|&&keep| keep).count();
    let n_trimmed = propensity.len() - n_kept;

    Ok(OverlapMask {
        mask,
        threshold,
        n_kept,
        n_trimmed,
    })
}

// ============================================================================
// 2. Abadie–Imbens (2006, 2011) Nearest-k Matching Estimator
// ============================================================================

/// Distance metric used by [`MatchingEstimator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MatchingMetric {
    /// Mahalanobis distance $(x_i - x_j)^\top \hat{\Sigma}^{-1} (x_i - x_j)$.
    Mahalanobis,
    /// Standardized Euclidean distance (columns divided by sample standard deviation).
    StandardizedEuclidean,
    /// Propensity-score distance $|e_i - e_j|$ using caller-provided propensity scores.
    Propensity {
        /// Propensity score vector of length `n`.
        scores: Vec<f64>,
    },
}

/// Configuration for [`MatchingEstimator::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchingConfig {
    /// Target causal estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Distance metric (default `MatchingMetric::Mahalanobis`).
    pub metric: MatchingMetric,
    /// Number of nearest opposite-arm neighbors $M \ge 1$ matched with replacement (default `4`).
    pub n_neighbors: usize,
    /// Optional maximum distance caliper; unmatched units outside caliper are dropped.
    pub caliper: Option<f64>,
    /// Enable Abadie–Imbens (2011) linear regression bias adjustment (default `true`).
    pub bias_adjustment: bool,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
}

impl Default for MatchingConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            metric: MatchingMetric::Mahalanobis,
            n_neighbors: 4,
            caliper: None,
            bias_adjustment: true,
            alpha: 0.05,
        }
    }
}

/// Result of [`MatchingEstimator::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchingResult {
    /// Estimated ATE or ATT.
    pub estimate: f64,
    /// Abadie–Imbens (2006) analytical standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` confidence interval.
    pub conf_int: ConfInt,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
    /// Number of units matched and retained in estimation.
    pub n_matched: usize,
    /// Number of eligible units dropped by the caliper constraint.
    pub n_dropped: usize,
    /// Weighted match-reuse count $K_M(i)$ for each observation $i \in 0..n$.
    pub match_counts: Vec<f64>,
}

/// Nearest-$k$ covariate / propensity-score matching estimator with Abadie–Imbens (2011)
/// regression bias adjustment and Abadie–Imbens (2006) analytical standard errors.
#[derive(Debug, Clone, Copy, Default)]
pub struct MatchingEstimator;

enum PreparedMetric {
    Mahalanobis {
        inv_corr: Mat<f64>,
        inv_sd: Vec<f64>,
    },
    Standardized {
        inv_sd: Vec<f64>,
    },
    Propensity {
        scores: Vec<f64>,
    },
}

impl PreparedMetric {
    fn build(x: MatRef<'_, f64>, metric: &MatchingMetric) -> SoResult<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        match metric {
            MatchingMetric::Mahalanobis => {
                let nf = n as f64;
                let denom = ((n - 1).max(1)) as f64;
                let mut means = vec![0.0_f64; p];
                let mut inv_sd = vec![0.0_f64; p];
                for j in 0..p {
                    let mut s = 0.0_f64;
                    let mut max_abs = 0.0_f64;
                    for i in 0..n {
                        let v = x[(i, j)];
                        s += v;
                        max_abs = max_abs.max(v.abs());
                    }
                    let mj = s / nf;
                    means[j] = mj;
                    let mut ss = 0.0_f64;
                    for i in 0..n {
                        let d = x[(i, j)] - mj;
                        ss += d * d;
                    }
                    let sd = (ss / denom).sqrt();
                    if sd.is_finite() && sd > 0.0 && sd > 64.0 * f64::EPSILON * max_abs {
                        inv_sd[j] = 1.0 / sd;
                    }
                }
                // Compute scale-free correlation matrix on standardized columns and invert via
                // relative-threshold symmetric eigendecomposition (zero jitter, exact invariance).
                let z = Mat::from_fn(n, p, |i, j| (x[(i, j)] - means[j]) * inv_sd[j]);
                let gram = gram_xtx(z.as_ref())?;
                let corr = Mat::from_fn(p, p, |i, j| 0.5 * (gram[(i, j)] + gram[(j, i)]) / denom);
                let eig = SymEigSolver::factor(corr.as_ref())?;
                let evals = eig.eigenvalues();
                let evecs = eig.eigenvectors();
                let max_ev = evals.iter().copied().fold(0.0_f64, f64::max);
                let mut inv_corr = Mat::<f64>::zeros(p, p);
                if max_ev > 0.0 && max_ev.is_finite() {
                    let tol = 1e-12 * max_ev;
                    for (k, &ev) in evals.iter().enumerate() {
                        if ev > tol {
                            let inv_ev = 1.0 / ev;
                            for c in 0..p {
                                let uck = evecs[(c, k)] * inv_ev;
                                for r in c..p {
                                    let prod = evecs[(r, k)] * uck;
                                    inv_corr[(r, c)] += prod;
                                    if r != c {
                                        inv_corr[(c, r)] += prod;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(Self::Mahalanobis { inv_corr, inv_sd })
            }
            MatchingMetric::StandardizedEuclidean => {
                let nf = n as f64;
                let denom = ((n - 1).max(1)) as f64;
                let mut inv_sd = vec![0.0_f64; p];
                for (j, slot) in inv_sd.iter_mut().enumerate() {
                    let mut m = 0.0_f64;
                    let mut max_abs = 0.0_f64;
                    for i in 0..n {
                        let v = x[(i, j)];
                        m += v;
                        max_abs = max_abs.max(v.abs());
                    }
                    m /= nf;
                    let mut ss = 0.0_f64;
                    for i in 0..n {
                        let d = x[(i, j)] - m;
                        ss += d * d;
                    }
                    let sd = (ss / denom).sqrt();
                    *slot = if sd.is_finite() && sd > 0.0 && sd > 64.0 * f64::EPSILON * max_abs {
                        1.0 / sd
                    } else {
                        0.0
                    };
                }
                Ok(Self::Standardized { inv_sd })
            }
            MatchingMetric::Propensity { scores } => {
                validate_vec_len("MatchingMetric::Propensity scores", scores.len(), n)?;
                validate_finite_slice("MatchingMetric::Propensity scores", scores)?;
                Ok(Self::Propensity {
                    scores: scores.clone(),
                })
            }
        }
    }

    fn distance(&self, x: MatRef<'_, f64>, i: usize, j: usize) -> f64 {
        let p = x.ncols();
        match self {
            Self::Mahalanobis { inv_corr, inv_sd } => {
                let mut diff = vec![0.0_f64; p];
                for (col, slot) in diff.iter_mut().enumerate() {
                    *slot = (x[(i, col)] - x[(j, col)]) * inv_sd[col];
                }
                let mut quad = 0.0_f64;
                for (r, &dr) in diff.iter().enumerate() {
                    let mut row_acc = 0.0_f64;
                    for (c, &dc) in diff.iter().enumerate() {
                        row_acc += inv_corr[(r, c)] * dc;
                    }
                    quad += dr * row_acc;
                }
                quad.max(0.0).sqrt()
            }
            Self::Standardized { inv_sd } => {
                let mut sq = 0.0_f64;
                for (col, &scale) in inv_sd.iter().enumerate() {
                    let d = (x[(i, col)] - x[(j, col)]) * scale;
                    sq += d * d;
                }
                sq.sqrt()
            }
            Self::Propensity { scores } => (scores[i] - scores[j]).abs(),
        }
    }
}

fn fit_ols_intercept_pred(
    x_arm: MatRef<'_, f64>,
    y_arm: &[f64],
    x_all: MatRef<'_, f64>,
) -> SoResult<Vec<f64>> {
    let n_arm = x_arm.nrows();
    let p = x_arm.ncols();
    if n_arm <= p + 1 {
        let m = mean_slice(y_arm);
        return Ok(vec![m; x_all.nrows()]);
    }
    // Center and equilibrate each covariate column so mixed column scales (e.g. [1e-8, 1e8])
    // never trip ColPivQrSolver's relative rank tolerance or drop valid bias-adjustment terms.
    let mut col_means = vec![0.0_f64; p];
    let mut col_inv_scales = vec![0.0_f64; p];
    let nf = n_arm as f64;
    for j in 0..p {
        let mut s = 0.0_f64;
        for i in 0..n_arm {
            s += x_arm[(i, j)];
        }
        let mean = s / nf;
        col_means[j] = mean;
        let mut ss = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for i in 0..n_arm {
            let d = x_arm[(i, j)] - mean;
            ss += d * d;
            max_abs = max_abs.max(x_arm[(i, j)].abs());
        }
        let sd = (ss / nf).sqrt();
        if sd.is_finite() && sd > 64.0 * f64::EPSILON * max_abs.max(0.0) && sd > 0.0 {
            let pow2 = 2.0_f64.powi((sd.log2().round() as i32).clamp(-1000, 1000));
            col_inv_scales[j] = 1.0 / pow2;
        }
    }
    let design_arm = Mat::from_fn(n_arm, p + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            (x_arm[(i, j - 1)] - col_means[j - 1]) * col_inv_scales[j - 1]
        }
    });
    let Ok(qr) = ColPivQrSolver::factor(design_arm.as_ref(), None) else {
        let m = mean_slice(y_arm);
        return Ok(vec![m; x_all.nrows()]);
    };
    let Ok(beta_col) = qr.solve_ls(col_ref_from_slice(y_arm)) else {
        let m = mean_slice(y_arm);
        return Ok(vec![m; x_all.nrows()]);
    };
    let beta = col_to_vec(beta_col.as_ref());
    let design_all = Mat::from_fn(x_all.nrows(), p + 1, |i, j| {
        if j == 0 {
            1.0
        } else {
            (x_all[(i, j - 1)] - col_means[j - 1]) * col_inv_scales[j - 1]
        }
    });
    mat_vec_mul(design_all.as_ref(), &beta)
}

fn nearest_k_indices(
    metric: &PreparedMetric,
    x: MatRef<'_, f64>,
    target: usize,
    pool: &[usize],
    k: usize,
    caliper: Option<f64>,
    exclude_self: bool,
) -> Vec<usize> {
    let mut dists: Vec<(f64, usize)> = Vec::with_capacity(pool.len());
    for &cand in pool {
        if exclude_self && cand == target {
            continue;
        }
        let d = metric.distance(x, target, cand);
        if caliper.is_none_or(|cap| d <= cap) {
            dists.push((d, cand));
        }
    }
    dists.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    dists.into_iter().take(k).map(|(_, idx)| idx).collect()
}

impl MatchingEstimator {
    /// Fit nearest-$k$ covariate or propensity-score matching with optional Abadie–Imbens
    /// regression bias correction and exact Abadie–Imbens (2006) analytical standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, invalid caliper/neighbor
    /// count, or if fewer than 2 matched units remain.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        config: &MatchingConfig,
    ) -> SoResult<MatchingResult> {
        let (n, _) = validate_x_and_y("MatchingEstimator::fit", x, y)?;
        validate_vec_len("MatchingEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("MatchingEstimator::fit treat", treat)?;
        validate_alpha("MatchingEstimator::fit", config.alpha)?;
        if config.n_neighbors == 0 {
            return Err(SoError::InvalidInput(
                "MatchingConfig::n_neighbors must be >= 1".to_owned(),
            ));
        }
        if let Some(cal) = config.caliper {
            validate_positive("MatchingConfig::caliper", cal)?;
        }

        let mut treated_rows = Vec::new();
        let mut control_rows = Vec::new();
        for (i, &d) in treat.iter().enumerate() {
            if d >= 0.5 {
                treated_rows.push(i);
            } else {
                control_rows.push(i);
            }
        }
        if treated_rows.len() < 2 || control_rows.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "MatchingEstimator treated/control arms".to_owned(),
                required: 2,
                actual: treated_rows.len().min(control_rows.len()),
            });
        }

        let metric = PreparedMetric::build(x, &config.metric)?;

        // Optional Abadie-Imbens (2011) linear regression bias-adjustment functions mu_0(x), mu_1(x).
        let (mu0_hat, mu1_hat) = if config.bias_adjustment {
            let x0 = subset_mat(x, &control_rows);
            let y0 = subset_slice(y, &control_rows);
            let x1 = subset_mat(x, &treated_rows);
            let y1 = subset_slice(y, &treated_rows);
            (
                Some(fit_ols_intercept_pred(x0.as_ref(), &y0, x)?),
                Some(fit_ols_intercept_pred(x1.as_ref(), &y1, x)?),
            )
        } else {
            (None, None)
        };

        // Determine eligible units to match based on ATE vs ATT.
        let targets: Vec<usize> = match config.estimand {
            CausalEstimand::Ate => (0..n).collect(),
            CausalEstimand::Att => treated_rows.clone(),
        };

        let m_req = config.n_neighbors;
        let matches: Vec<(usize, Vec<usize>)> = targets
            .par_iter()
            .map(|&i| {
                let pool = if treat[i] >= 0.5 {
                    &control_rows
                } else {
                    &treated_rows
                };
                let nbrs = nearest_k_indices(
                    &metric,
                    x,
                    i,
                    pool,
                    m_req.min(pool.len()),
                    config.caliper,
                    false,
                );
                (i, nbrs)
            })
            .collect();

        let mut match_counts = vec![0.0_f64; n];
        let mut tau_i_vals = Vec::with_capacity(targets.len());
        let mut matched_flags = vec![false; n];
        let mut n_dropped = 0usize;

        for (i, nbrs) in &matches {
            if nbrs.is_empty() {
                n_dropped += 1;
                continue;
            }
            matched_flags[*i] = true;
            let k_actual = nbrs.len() as f64;
            let w_nbr = 1.0 / k_actual;
            for &j in nbrs {
                match_counts[j] += w_nbr;
            }
            let is_treated = treat[*i] >= 0.5;
            let imputed = if is_treated {
                let sum_cf: f64 = nbrs
                    .iter()
                    .map(|&j| {
                        let bias_corr = mu0_hat.as_ref().map_or(0.0, |m0| m0[*i] - m0[j]);
                        y[j] + bias_corr
                    })
                    .sum();
                y[*i] - sum_cf / k_actual
            } else {
                let sum_cf: f64 = nbrs
                    .iter()
                    .map(|&j| {
                        let bias_corr = mu1_hat.as_ref().map_or(0.0, |m1| m1[*i] - m1[j]);
                        y[j] + bias_corr
                    })
                    .sum();
                sum_cf / k_actual - y[*i]
            };
            tau_i_vals.push((*i, imputed));
        }

        let n_matched = tau_i_vals.len();
        if n_matched < 2 {
            return Err(SoError::InsufficientObservations {
                context: "MatchingEstimator matched sample".to_owned(),
                required: 2,
                actual: n_matched,
            });
        }

        let estimate = tau_i_vals.iter().map(|&(_, t)| t).sum::<f64>() / (n_matched as f64);

        // Conditional variance sigma_i^2 via nearest-L same-arm matches (Abadie & Imbens 2006 Eq. 14).
        let l_var = m_req.max(2);
        let sigma2: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|i| {
                let pool = if treat[i] >= 0.5 {
                    &treated_rows
                } else {
                    &control_rows
                };
                let k_same = l_var.min(pool.len().saturating_sub(1));
                if k_same == 0 {
                    return 0.0;
                }
                let same_nbrs = nearest_k_indices(&metric, x, i, pool, k_same, None, true);
                let l_f = same_nbrs.len() as f64;
                if l_f == 0.0 {
                    return 0.0;
                }
                let y_bar = same_nbrs.iter().map(|&j| y[j]).sum::<f64>() / l_f;
                let diff = y[i] - y_bar;
                (l_f / (l_f + 1.0)) * diff * diff
            })
            .collect();

        let mf = m_req as f64;
        let n_m_f = n_matched as f64;
        let het_ss: f64 = tau_i_vals
            .iter()
            .map(|&(_, ti)| (ti - estimate).powi(2))
            .sum();

        let var_est = match config.estimand {
            CausalEstimand::Ate => {
                let cond_var_term: f64 = (0..n)
                    .map(|i| {
                        let km = match_counts[i];
                        (km * km + ((2.0 * mf - 1.0) / mf) * km) * sigma2[i]
                    })
                    .sum();
                let cond_floor: f64 = (0..n)
                    .map(|i| {
                        let base = if matched_flags[i] { 1.0 } else { 0.0 };
                        (base + match_counts[i]).powi(2) * sigma2[i]
                    })
                    .sum();
                ((het_ss + cond_var_term).max(cond_floor)) / (n_m_f * n_m_f)
            }
            CausalEstimand::Att => {
                let adj_ctrl: f64 = control_rows
                    .iter()
                    .map(|&i| {
                        let km = match_counts[i];
                        (km * km - km / mf) * sigma2[i]
                    })
                    .sum();
                let cond_floor: f64 = treated_rows
                    .iter()
                    .filter(|&&i| matched_flags[i])
                    .map(|&i| sigma2[i])
                    .sum::<f64>()
                    + control_rows
                        .iter()
                        .map(|&i| match_counts[i].powi(2) * sigma2[i])
                        .sum::<f64>();
                ((het_ss + adj_ctrl).max(cond_floor)) / (n_m_f * n_m_f)
            }
        };

        let std_error = var_est.max(0.0).sqrt();
        let z_stat = if std_error > 0.0 {
            estimate / std_error
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);
        let half = normal_crit(config.alpha) * std_error;
        let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - config.alpha)?;

        Ok(MatchingResult {
            estimate,
            std_error,
            z_stat,
            p_value,
            conf_int,
            estimand: config.estimand,
            n_matched,
            n_dropped,
            match_counts,
        })
    }
}

// ============================================================================
// 3. Classical Propensity-Score & Doubly Robust Estimators (IPW, AIPW, TMLE)
// ============================================================================

/// Shared inference result returned by [`IpwEstimator`] and [`AipwEstimator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassicalCausalResult {
    /// Point estimate of the causal effect (ATE or ATT).
    pub estimate: f64,
    /// Analytical influence-function standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` normal confidence interval.
    pub conf_int: ConfInt,
    /// Observation-level centered influence function values $\hat{\psi}_i$.
    pub influence_function: Vec<f64>,
    /// Clipped estimated propensity scores $\hat{e}(X_i)$.
    pub propensity_scores: Vec<f64>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
}

fn finalize_eif_result(
    estimate: f64,
    eif_centered: Vec<f64>,
    propensity_scores: Vec<f64>,
    estimand: CausalEstimand,
    alpha: f64,
) -> SoResult<ClassicalCausalResult> {
    let n = eif_centered.len();
    let var = if n >= 2 {
        eif_centered.iter().map(|&v| v * v).sum::<f64>() / ((n * (n - 1)) as f64)
    } else {
        0.0
    };
    let std_error = var.max(0.0).sqrt();
    let z_stat = if std_error > 0.0 {
        estimate / std_error
    } else {
        0.0
    };
    let p_value = normal_two_sided_p(z_stat);
    let half = normal_crit(alpha) * std_error;
    let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - alpha)?;

    Ok(ClassicalCausalResult {
        estimate,
        std_error,
        z_stat,
        p_value,
        conf_int,
        influence_function: eif_centered,
        propensity_scores,
        n_obs: n,
        estimand,
    })
}

/// Configuration for [`IpwEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IpwConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Use stabilized Hajek weights (`true`, default) instead of raw Horvitz–Thompson (`false`).
    pub stabilized: bool,
    /// Number of cross-fitting folds (`>= 2` cross-fits propensity; `1` fits in-sample; default `5`).
    pub n_folds: usize,
    /// Symmetric clipping floor/ceiling for propensity scores (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for IpwConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            stabilized: true,
            n_folds: 5,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Inverse Probability Weighting (Horvitz–Thompson and Stabilized Hajek IPW) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct IpwEstimator;

impl IpwEstimator {
    /// Fit IPW (Horvitz–Thompson or Stabilized Hajek) for ATE or ATT with analytical
    /// influence-function standard errors.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or propensity fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        propensity_factory: &dyn ClassifierFactory,
        config: &IpwConfig,
    ) -> SoResult<ClassicalCausalResult> {
        let (n, _) = validate_x_and_y("IpwEstimator::fit", x, y)?;
        validate_vec_len("IpwEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("IpwEstimator::fit treat", treat)?;
        validate_propensity_clip("IpwEstimator::fit", config.propensity_clip)?;
        validate_alpha("IpwEstimator::fit", config.alpha)?;

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 2 || n - n_treated < 2 {
            return Err(SoError::InsufficientObservations {
                context: "IpwEstimator::fit treatment arms".to_owned(),
                required: 2,
                actual: n_treated.min(n - n_treated),
            });
        }

        let prop = if config.n_folds <= 1 {
            let fitted = propensity_factory.fit(x, treat, None, config.seed)?;
            fitted
                .predict_proba(x)?
                .into_iter()
                .map(|p| p.clamp(config.propensity_clip, 1.0 - config.propensity_clip))
                .collect::<Vec<_>>()
        } else {
            let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
            let mut rng = SoRng::seed(config.seed);
            let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
            cross_fit_classifier(
                x,
                treat,
                &folds,
                propensity_factory,
                config.propensity_clip,
                rng.split_stream(1).seed_value(),
            )?
        };

        let nf = n as f64;
        let (estimate, eif) = match (config.estimand, config.stabilized) {
            (CausalEstimand::Ate, false) => {
                let raw: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        d * y[i] / e - (1.0 - d) * y[i] / (1.0 - e)
                    })
                    .collect();
                let est = mean_slice(&raw);
                let centered: Vec<f64> = raw.into_iter().map(|v| v - est).collect();
                (est, centered)
            }
            (CausalEstimand::Ate, true) => {
                let w1: Vec<f64> = (0..n).map(|i| treat[i] / prop[i]).collect();
                let w0: Vec<f64> = (0..n).map(|i| (1.0 - treat[i]) / (1.0 - prop[i])).collect();
                let sum_w1: f64 = w1.iter().sum();
                let sum_w0: f64 = w0.iter().sum();
                let mu1 = w1.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w1;
                let mu0 = w0.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w0;
                let est = mu1 - mu0;
                let bar_w1 = sum_w1 / nf;
                let bar_w0 = sum_w0 / nf;
                let centered: Vec<f64> = (0..n)
                    .map(|i| w1[i] * (y[i] - mu1) / bar_w1 - w0[i] * (y[i] - mu0) / bar_w0)
                    .collect();
                (est, centered)
            }
            (CausalEstimand::Att, false) => {
                let p_hat = (n_treated as f64) / nf;
                let mut est = 0.0_f64;
                for i in 0..n {
                    let d = treat[i];
                    let e = prop[i];
                    est += (d - (1.0 - d) * e / (1.0 - e)) * y[i];
                }
                est /= nf * p_hat;
                let centered: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        ((d - (1.0 - d) * e / (1.0 - e)) * y[i] - d * est) / p_hat
                    })
                    .collect();
                (est, centered)
            }
            (CausalEstimand::Att, true) => {
                let p_hat = (n_treated as f64) / nf;
                let w0: Vec<f64> = (0..n)
                    .map(|i| (1.0 - treat[i]) * prop[i] / (1.0 - prop[i]))
                    .collect();
                let sum_w0: f64 = w0.iter().sum();
                let mu1 = treat
                    .iter()
                    .zip(y.iter())
                    .map(|(&d, &yi)| d * yi)
                    .sum::<f64>()
                    / (n_treated as f64);
                let mu0 = w0.iter().zip(y.iter()).map(|(&w, &yi)| w * yi).sum::<f64>() / sum_w0;
                let est = mu1 - mu0;
                let bar_w0 = sum_w0 / nf;
                let centered: Vec<f64> = (0..n)
                    .map(|i| treat[i] * (y[i] - mu1) / p_hat - w0[i] * (y[i] - mu0) / bar_w0)
                    .collect();
                (est, centered)
            }
        };

        finalize_eif_result(estimate, eif, prop, config.estimand, config.alpha)
    }
}

/// Configuration for [`AipwEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AipwConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Number of cross-fitting folds (`>= 2`; default `5`).
    pub n_folds: usize,
    /// Symmetric propensity clipping margin (default `0.01`).
    pub propensity_clip: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for AipwConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            n_folds: 5,
            propensity_clip: 0.01,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Cross-fitted Doubly Robust Augmented IPW (AIPW) estimator with exact Efficient
/// Influence Function (EIF) standard errors.
#[derive(Debug, Clone, Copy, Default)]
pub struct AipwEstimator;

impl AipwEstimator {
    /// Fit cross-fitted AIPW for ATE or ATT using arbitrary `outcome_factory` and
    /// `propensity_factory` nuisance learners.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        outcome_factory: &dyn RegressorFactory,
        propensity_factory: &dyn ClassifierFactory,
        config: &AipwConfig,
    ) -> SoResult<ClassicalCausalResult> {
        let (n, _) = validate_x_and_y("AipwEstimator::fit", x, y)?;
        validate_vec_len("AipwEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("AipwEstimator::fit treat", treat)?;
        validate_propensity_clip("AipwEstimator::fit", config.propensity_clip)?;
        validate_alpha("AipwEstimator::fit", config.alpha)?;

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "AipwEstimator::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
        let mut rng = SoRng::seed(config.seed);
        let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
        let mask0: Vec<bool> = treat.iter().map(|&d| d < 0.5).collect();
        let mask1: Vec<bool> = treat.iter().map(|&d| d >= 0.5).collect();

        let prop = cross_fit_classifier(
            x,
            treat,
            &folds,
            propensity_factory,
            config.propensity_clip,
            rng.split_stream(1).seed_value(),
        )?;
        let mu0 = cross_fit_subset_regressor(
            x,
            y,
            Some(&mask0),
            &folds,
            outcome_factory,
            rng.split_stream(2).seed_value(),
        )?;
        let mu1 = match config.estimand {
            CausalEstimand::Ate => Some(cross_fit_subset_regressor(
                x,
                y,
                Some(&mask1),
                &folds,
                outcome_factory,
                rng.split_stream(3).seed_value(),
            )?),
            CausalEstimand::Att => None,
        };

        let nf = n as f64;
        let (estimate, eif) = match config.estimand {
            CausalEstimand::Ate => {
                let m1 = mu1.as_deref().unwrap_or(&mu0);
                let scores: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        m1[i] - mu0[i] + d * (y[i] - m1[i]) / e
                            - (1.0 - d) * (y[i] - mu0[i]) / (1.0 - e)
                    })
                    .collect();
                let est = mean_slice(&scores);
                let centered: Vec<f64> = scores.into_iter().map(|v| v - est).collect();
                (est, centered)
            }
            CausalEstimand::Att => {
                let p_hat = (n_treated as f64) / nf;
                let mut sum_num = 0.0_f64;
                for i in 0..n {
                    let d = treat[i];
                    let e = prop[i];
                    sum_num += d * (y[i] - mu0[i]) - (1.0 - d) * (e / (1.0 - e)) * (y[i] - mu0[i]);
                }
                let est = sum_num / (nf * p_hat);
                let centered: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let e = prop[i];
                        (d * (y[i] - mu0[i] - est) - (1.0 - d) * (e / (1.0 - e)) * (y[i] - mu0[i]))
                            / p_hat
                    })
                    .collect();
                (est, centered)
            }
        };

        finalize_eif_result(estimate, eif, prop, config.estimand, config.alpha)
    }
}

// ============================================================================
// 4. Targeted Maximum Likelihood Estimation (van der Laan & Rubin 2006)
// ============================================================================

/// Configuration for [`TmleEstimator::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TmleConfig {
    /// Target estimand (`Ate` or `Att`; default `Ate`).
    pub estimand: CausalEstimand,
    /// Number of cross-fitting folds (`>= 2` for CV-TMLE; `1` for classical in-sample TMLE; default `5`).
    pub n_folds: usize,
    /// Symmetric propensity clipping margin (default `0.01`).
    pub propensity_clip: f64,
    /// Maximum 1D Newton-Raphson targeting iterations (default `100`).
    pub max_iter: usize,
    /// Convergence tolerance on targeting score $|s(\epsilon)|$ (default `1e-10`).
    pub tol: f64,
    /// Significance level for normal confidence interval (default `0.05`).
    pub alpha: f64,
    /// Deterministic RNG seed (default `42`).
    pub seed: u64,
}

impl Default for TmleConfig {
    fn default() -> Self {
        Self {
            estimand: CausalEstimand::Ate,
            n_folds: 5,
            propensity_clip: 0.01,
            max_iter: 100,
            tol: 1e-10,
            alpha: 0.05,
            seed: 42,
        }
    }
}

/// Fitted Targeted Maximum Likelihood Estimation (TMLE) result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmleResult {
    /// Rescaled TMLE point estimate (ATE or ATT).
    pub estimate: f64,
    /// Exact Efficient Influence Function (EIF) standard error.
    pub std_error: f64,
    /// Asymptotic $z$-statistic.
    pub z_stat: f64,
    /// Two-sided $p$-value.
    pub p_value: f64,
    /// `(1 - alpha)` normal confidence interval.
    pub conf_int: ConfInt,
    /// Estimated logistic fluctuation parameter $\hat{\epsilon}$.
    pub epsilon: f64,
    /// Whether the 1D targeting MLE converged within tolerance.
    pub converged: bool,
    /// Number of Newton targeting iterations performed.
    pub iterations: usize,
    /// Observation-level Efficient Influence Function values on original outcome scale.
    pub influence_function: Vec<f64>,
    /// Clipped propensity scores $\hat{g}(X_i)$.
    pub propensity_scores: Vec<f64>,
    /// Sample size $n$.
    pub n_obs: usize,
    /// Target estimand (`Ate` or `Att`).
    pub estimand: CausalEstimand,
}

/// Exact overflow-free quasi-binomial log-likelihood $\sum_i [y_i^* \eta_i - \mathrm{softplus}(\eta_i)]$.
fn quasi_binom_ll(y_scaled: &[f64], offset: &[f64], clever_h: &[f64], eps: f64) -> f64 {
    let mut ll = 0.0_f64;
    for ((&yi, &eta0), &hi) in y_scaled.iter().zip(offset.iter()).zip(clever_h.iter()) {
        let eta = eta0 + eps * hi;
        let sp = if eta >= 0.0 {
            eta + (-eta).exp().ln_1p()
        } else {
            eta.exp().ln_1p()
        };
        ll += yi * eta - sp;
    }
    ll
}

/// Safeguarded 1D Newton-Raphson solver for the TMLE logistic fluctuation MLE $\hat{\epsilon}$.
fn solve_tmle_fluctuation(
    y_scaled: &[f64],
    offset: &[f64],
    clever_h: &[f64],
    max_iter: usize,
    tol: f64,
) -> (f64, bool, usize) {
    let n = y_scaled.len() as f64;
    let mut eps = 0.0_f64;
    let mut cur_ll = quasi_binom_ll(y_scaled, offset, clever_h, eps);
    let mut converged = false;
    let mut iters = 0usize;

    for it in 0..max_iter {
        iters = it + 1;
        let mut grad = 0.0_f64;
        let mut neg_hess = 0.0_f64;
        for ((&yi, &eta0), &hi) in y_scaled.iter().zip(offset.iter()).zip(clever_h.iter()) {
            let p = sigmoid(eta0 + eps * hi);
            grad += hi * (yi - p);
            neg_hess += hi * hi * p * (1.0 - p);
        }
        if (grad / n).abs() <= tol {
            converged = true;
            break;
        }
        if neg_hess <= 1e-18 || !neg_hess.is_finite() {
            break;
        }
        let raw_step = (grad / neg_hess).clamp(-5.0, 5.0);
        let mut step = raw_step;
        let mut accepted = false;
        for _ in 0..30 {
            let cand = eps + step;
            let cand_ll = quasi_binom_ll(y_scaled, offset, clever_h, cand);
            if cand_ll.is_finite() && cand_ll >= cur_ll - 1e-12 * cur_ll.abs().max(1.0) {
                eps = cand;
                cur_ll = cand_ll;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted || step.abs() <= tol * eps.abs().max(1.0) {
            converged = (grad / n).abs() <= tol.max(1e-6);
            break;
        }
    }
    (eps, converged, iters)
}

/// Targeted Maximum Likelihood Estimation (van der Laan & Rubin 2006) with bounded-outcome
/// logistic fluctuation targeting and exact Efficient Influence Function inference.
#[derive(Debug, Clone, Copy, Default)]
pub struct TmleEstimator;

impl TmleEstimator {
    /// Fit TMLE (or CV-TMLE when `config.n_folds >= 2`) for ATE or ATT.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-binary treatment, or nuisance fitting failure.
    pub fn fit(
        y: &[f64],
        treat: &[f64],
        x: MatRef<'_, f64>,
        outcome_factory: &dyn RegressorFactory,
        propensity_factory: &dyn ClassifierFactory,
        config: &TmleConfig,
    ) -> SoResult<TmleResult> {
        let (n, _) = validate_x_and_y("TmleEstimator::fit", x, y)?;
        validate_vec_len("TmleEstimator::fit treat", treat.len(), n)?;
        validate_binary_slice("TmleEstimator::fit treat", treat)?;
        validate_propensity_clip("TmleEstimator::fit", config.propensity_clip)?;
        validate_alpha("TmleEstimator::fit", config.alpha)?;
        validate_positive("TmleConfig::tol", config.tol)?;
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "TmleConfig::max_iter must be >= 1".to_owned(),
            ));
        }

        let n_treated = treat.iter().filter(|&&d| d >= 0.5).count();
        if n_treated < 4 || n - n_treated < 4 {
            return Err(SoError::InsufficientObservations {
                context: "TmleEstimator::fit treatment arms".to_owned(),
                required: 4,
                actual: n_treated.min(n - n_treated),
            });
        }

        // Step 1: Bounded outcome transformation to [0, 1].
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &yi in y {
            y_min = y_min.min(yi);
            y_max = y_max.max(yi);
        }
        let span = y_max - y_min;
        if span <= 1e-15 {
            let conf_int = ConfInt::new(0.0, 0.0, 1.0 - config.alpha)?;
            return Ok(TmleResult {
                estimate: 0.0,
                std_error: 0.0,
                z_stat: 0.0,
                p_value: 1.0,
                conf_int,
                epsilon: 0.0,
                converged: true,
                iterations: 0,
                influence_function: vec![0.0; n],
                propensity_scores: vec![(n_treated as f64) / (n as f64); n],
                n_obs: n,
                estimand: config.estimand,
            });
        }
        let y_scaled: Vec<f64> = y.iter().map(|&yi| (yi - y_min) / span).collect();

        // Step 2: Fit initial outcome models Q^0(0, X), Q^0(1, X) and propensity g(X).
        let (q0_raw, q1_raw, prop) = if config.n_folds <= 1 {
            let rng = SoRng::seed(config.seed);
            let idx0: Vec<usize> = (0..n).filter(|&i| treat[i] < 0.5).collect();
            let idx1: Vec<usize> = (0..n).filter(|&i| treat[i] >= 0.5).collect();
            let g_fit = propensity_factory.fit(x, treat, None, rng.split_stream(1).seed_value())?;
            let p_vec: Vec<f64> = g_fit
                .predict_proba(x)?
                .into_iter()
                .map(|p| p.clamp(config.propensity_clip, 1.0 - config.propensity_clip))
                .collect();
            let x0 = subset_mat(x, &idx0);
            let y0 = subset_slice(&y_scaled, &idx0);
            let q0_fit =
                outcome_factory.fit(x0.as_ref(), &y0, None, rng.split_stream(2).seed_value())?;
            let x1 = subset_mat(x, &idx1);
            let y1 = subset_slice(&y_scaled, &idx1);
            let q1_fit =
                outcome_factory.fit(x1.as_ref(), &y1, None, rng.split_stream(3).seed_value())?;
            (q0_fit.predict(x)?, q1_fit.predict(x)?, p_vec)
        } else {
            let strata: Vec<i32> = treat.iter().map(|&d| i32::from(d >= 0.5)).collect();
            let mut rng = SoRng::seed(config.seed);
            let folds = build_folds(n, config.n_folds, Some(&strata), None, &mut rng)?;
            let mask0: Vec<bool> = treat.iter().map(|&d| d < 0.5).collect();
            let mask1: Vec<bool> = treat.iter().map(|&d| d >= 0.5).collect();

            let p_vec = cross_fit_classifier(
                x,
                treat,
                &folds,
                propensity_factory,
                config.propensity_clip,
                rng.split_stream(1).seed_value(),
            )?;
            let q0 = cross_fit_subset_regressor(
                x,
                &y_scaled,
                Some(&mask0),
                &folds,
                outcome_factory,
                rng.split_stream(2).seed_value(),
            )?;
            let q1 = cross_fit_subset_regressor(
                x,
                &y_scaled,
                Some(&mask1),
                &folds,
                outcome_factory,
                rng.split_stream(3).seed_value(),
            )?;
            (q0, q1, p_vec)
        };

        // Step 3: Clever covariates & 1D logistic fluctuation targeting.
        let q_eps = 1e-6;
        let nf = n as f64;
        let p_treat = (n_treated as f64) / nf;

        let mut h1 = Vec::with_capacity(n);
        let mut h0 = Vec::with_capacity(n);
        let mut h_obs = Vec::with_capacity(n);
        let mut offset_obs = Vec::with_capacity(n);
        let mut logit_q1 = Vec::with_capacity(n);
        let mut logit_q0 = Vec::with_capacity(n);

        for i in 0..n {
            let g = prop[i];
            let (h1_i, h0_i) = match config.estimand {
                CausalEstimand::Ate => (1.0 / g, -1.0 / (1.0 - g)),
                CausalEstimand::Att => (1.0 / p_treat, -g / (p_treat * (1.0 - g))),
            };
            let lq1 = logit_clipped(q1_raw[i], q_eps);
            let lq0 = logit_clipped(q0_raw[i], q_eps);
            h1.push(h1_i);
            h0.push(h0_i);
            logit_q1.push(lq1);
            logit_q0.push(lq0);
            if treat[i] >= 0.5 {
                h_obs.push(h1_i);
                offset_obs.push(lq1);
            } else {
                h_obs.push(h0_i);
                offset_obs.push(lq0);
            }
        }

        let (epsilon, converged, iterations) =
            solve_tmle_fluctuation(&y_scaled, &offset_obs, &h_obs, config.max_iter, config.tol);

        // Step 4: Targeted predictions Q* rescaled to original Y scale + exact EIF variance.
        let mut mu1_star = Vec::with_capacity(n);
        let mut mu0_star = Vec::with_capacity(n);
        for i in 0..n {
            let q1_s = sigmoid(logit_q1[i] + epsilon * h1[i]);
            let q0_s = sigmoid(logit_q0[i] + epsilon * h0[i]);
            mu1_star.push(y_min + span * q1_s);
            mu0_star.push(y_min + span * q0_s);
        }

        let (estimate, eif) = match config.estimand {
            CausalEstimand::Ate => {
                let est = (0..n).map(|i| mu1_star[i] - mu0_star[i]).sum::<f64>() / nf;
                let eif_vec: Vec<f64> = (0..n)
                    .map(|i| {
                        let mu_a = if treat[i] >= 0.5 {
                            mu1_star[i]
                        } else {
                            mu0_star[i]
                        };
                        (mu1_star[i] - mu0_star[i] - est) + h_obs[i] * (y[i] - mu_a)
                    })
                    .collect();
                (est, eif_vec)
            }
            CausalEstimand::Att => {
                let est = (0..n)
                    .filter(|&i| treat[i] >= 0.5)
                    .map(|i| mu1_star[i] - mu0_star[i])
                    .sum::<f64>()
                    / (n_treated as f64);
                let eif_vec: Vec<f64> = (0..n)
                    .map(|i| {
                        let d = treat[i];
                        let g = prop[i];
                        (d * (y[i] - mu0_star[i] - est)
                            - (1.0 - d) * (g / (1.0 - g)) * (y[i] - mu0_star[i]))
                            / p_treat
                    })
                    .collect();
                (est, eif_vec)
            }
        };

        let var = eif.iter().map(|&v| v * v).sum::<f64>() / ((n * (n - 1)) as f64);
        let std_error = var.max(0.0).sqrt();
        let z_stat = if std_error > 0.0 {
            estimate / std_error
        } else {
            0.0
        };
        let p_value = normal_two_sided_p(z_stat);
        let half = normal_crit(config.alpha) * std_error;
        let conf_int = ConfInt::new(estimate - half, estimate + half, 1.0 - config.alpha)?;

        Ok(TmleResult {
            estimate,
            std_error,
            z_stat,
            p_value,
            conf_int,
            epsilon,
            converged,
            iterations,
            influence_function: eif,
            propensity_scores: prop,
            n_obs: n,
            estimand: config.estimand,
        })
    }
}
