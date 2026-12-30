//! Multidimensional Item Response Theory ([`MirtModel`], R `mirt` parity):
//!
//! - Dichotomous ([`ItemType::Rasch1Pl`], [`ItemType::TwoPl`], [`ItemType::ThreePl`],
//!   [`ItemType::FourPl`]) and polytomous ([`ItemType::Grm`], [`ItemType::Gpcm`]) slope–intercept
//!   item models in $D \ge 1$ latent dimensions with cancellation-free log-space evaluation.
//! - Exploratory (echelon identification, $\Sigma_\theta = I_D$) and confirmatory (`factor_mask`,
//!   optional free correlated factor covariance $\Sigma_\theta$) estimation via:
//!   - [`MirtAlgorithm::Em`]: Bock–Aitkin (1981) tensor-product Gauss–Hermite EM with
//!     Varadhan–Roland SQUAREM acceleration (strict SPD + unit-diagonal guard on $\Sigma_\theta$).
//!   - [`MirtAlgorithm::Mhrm`]: Cai (2010) Metropolis–Hastings Robbins–Monro stochastic
//!     approximation with Polyak–Ruppert tail averaging for higher-dimensional $D \ge 3$ models.
//! - Person scoring (`score_eap`, `score_map`, `score_mle` with `at_boundary` detection and
//!   singular boundary Hessian guard), Fisher item & test information, Orlando–Thissen (2000) /
//!   Kang–Chen (2008) $S\text{-}\chi^2$ item fit, Maydeu-Olivares & Joe (2006) limited-information
//!   $M_2$, Mantel–Haenszel DIF ([`mantel_haenszel_dif`]), and two-group likelihood-ratio DIF
//!   ([`lr_dif`]).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_dist::{ChiSquared, ContinuousDist};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, mat_mul, mat_vec_mul, ordered_q_columns,
};
use so_optim::{
    Bounds, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective, minimize_lbfgs,
    minimize_lbfgs_b,
};
use so_special::{
    NeumaierSum, expit, gauss_hermite_nodes_weights, log1mexp, logit, logsumexp, softplus,
};

use crate::utils::{
    aic_bic, equilibrated_col_rank, invert_symmetric_safe, invert_symmetric_spd, serde_mat,
    symmetrize,
};

/// Item response model family for an individual item in [`MirtModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemType {
    /// Rasch / 1-Parameter Logistic dichotomous model.
    Rasch1Pl,
    /// 2-Parameter Logistic dichotomous model (default).
    #[default]
    TwoPl,
    /// 3-Parameter Logistic dichotomous model with lower guessing asymptote $c_j \in (0, 1)$.
    ThreePl,
    /// 4-Parameter Logistic dichotomous model with asymptotes $0 < c_j < u_j < 1$.
    FourPl,
    /// Samejima (1969) Graded Response Model for ordered polytomous items ($K_j \ge 2$).
    Grm,
    /// Muraki (1992) Generalized Partial Credit Model for ordered polytomous items ($K_j \ge 2$).
    Gpcm,
}

/// Estimation algorithm for [`MirtModel::fit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MirtAlgorithm {
    /// Bock–Aitkin (1981) Gauss–Hermite quadrature EM with SQUAREM acceleration (default; $D \le 3$).
    #[default]
    Em,
    /// Cai (2010) Metropolis–Hastings Robbins–Monro stochastic approximation ($D \ge 3$ or arbitrary $D$).
    Mhrm,
}

/// Configuration for [`MirtModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirtConfig {
    /// Number of latent dimensions $D \ge 1$ (default `1`).
    pub n_factors: usize,
    /// Item model families: empty defaults to `TwoPl` (dichotomous) / `Grm` (polytomous),
    /// length `1` broadcasts to all items, or explicit length `J`.
    pub item_types: Vec<ItemType>,
    /// Estimation algorithm (`Em` or `Mhrm`; default `Em`).
    pub algorithm: MirtAlgorithm,
    /// Quadrature points per dimension for `Em` (`None` defaults to `21`/`15`/`9` for $D=1/2/3$).
    pub n_quad: Option<usize>,
    /// Optional confirmatory $J \times D$ loading mask (`None` = exploratory echelon identification).
    pub factor_mask: Option<Vec<Vec<bool>>>,
    /// Estimate free off-diagonal factor correlations in $\Sigma_\theta$ (confirmatory $D \ge 2$; default `false`).
    pub estimate_factor_cov: bool,
    /// Fix Rasch slope to `1.0` (`true`, default) vs. estimate shared 1PL slope $a > 0$ (`false`).
    pub rasch_fixed_slope: bool,
    /// Optional Gaussian prior `(mean, sd)` on logit guessing $g_j = \operatorname{logit}(c_j)$ for
    /// `ThreePl` / `FourPl` (default `Some((-1.386_294_361_119_890_6, 1.0))` $\approx \text{mode } c = 0.2$).
    pub guessing_prior: Option<(f64, f64)>,
    /// Maximum EM iterations (default `300`).
    pub max_iter: usize,
    /// Convergence tolerance on marginal log-likelihood and parameter change (default `1e-5`).
    pub tol: f64,
    /// Burn-in steps for `Mhrm` (default `80`).
    pub mhrm_burnin: usize,
    /// Stochastic-approximation steps for `Mhrm` (default `200`).
    pub mhrm_iter: usize,
    /// Polyak–Ruppert averaging window at the end of `Mhrm` (default `80`).
    pub mhrm_avg: usize,
    /// Robbins–Monro gain decay exponent $\alpha \in (0.5, 1.0]$ (default `0.75`).
    pub mhrm_step_power: f64,
    /// Deterministic PRNG seed for `Mhrm` (default `42`).
    pub seed: u64,
}

impl Default for MirtConfig {
    fn default() -> Self {
        Self {
            n_factors: 1,
            item_types: Vec::new(),
            algorithm: MirtAlgorithm::Em,
            n_quad: None,
            factor_mask: None,
            estimate_factor_cov: false,
            rasch_fixed_slope: true,
            guessing_prior: Some((-1.386_294_361_119_890_6, 1.0)),
            max_iter: 300,
            tol: 1e-5,
            mhrm_burnin: 80,
            mhrm_iter: 200,
            mhrm_avg: 80,
            mhrm_step_power: 0.75,
            seed: 42,
        }
    }
}

/// Fitted parameters for a single item in [`MirtFit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MirtItemParams {
    /// Item model family.
    pub item_type: ItemType,
    /// Number of response categories $K_j \ge 2$.
    pub n_categories: usize,
    /// Discrimination / slope vector $a_j \in \mathbb{R}^D$.
    pub slopes: Vec<f64>,
    /// Intercepts $d_j$ (length `1` for dichotomous, $K_j - 1$ for `Grm`/`Gpcm`).
    pub intercepts: Vec<f64>,
    /// Lower guessing asymptote $c_j \in [0, 1)$ (`0.0` except `ThreePl`/`FourPl`).
    pub guessing: f64,
    /// Upper slipping asymptote $u_j \in (0, 1]$ (`1.0` except `FourPl`).
    pub upper_asymptote: f64,
    /// Traditional unidimensional difficulty $b_j = -d_j / a_{j,0}$ (`Some` for $D = 1$ dichotomous).
    pub difficulty: Option<f64>,
}

/// Person latent-trait scoring output from [`MirtFit::score_eap`], [`MirtFit::score_map`],
/// or [`MirtFit::score_mle`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonScoreResult {
    /// Estimated latent scores $\hat{\theta}$ of shape `(N, D)`.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Standard errors / posterior SDs of shape `(N, D)`.
    #[serde(with = "serde_mat")]
    pub std_errors: Mat<f64>,
    /// Boundary flag per examinee (`true` when `score_mle` hits `[-6, 6]^D` box bounds or
    /// extreme all-0 / all-max response pattern).
    pub at_boundary: Vec<bool>,
}

/// Orlando–Thissen (2000) / Kang–Chen (2008) item-fit $S\text{-}\chi^2$ diagnostic row.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ItemFitSChi2 {
    /// Item index $j$.
    pub item_index: usize,
    /// $S\text{-}\chi^2_j$ statistic.
    pub s_chi2: f64,
    /// Degrees of freedom $B_j (K_j - 1) - \dim(\psi_j)$.
    pub df: usize,
    /// Upper-tail $\chi^2_{\text{df}}$ p-value (`f64::NAN` if `df == 0`).
    pub p_value: f64,
    /// Number of pooled rest-score bins $B_j$.
    pub n_bins: usize,
}

/// Maydeu-Olivares & Joe (2006) limited-information $M_2$ global fit summary.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct M2FitResult {
    /// Limited-information $M_2$ statistic.
    pub m2: f64,
    /// Degrees of freedom $S - t$.
    pub df: usize,
    /// Upper-tail $\chi^2_{\text{df}}$ p-value.
    pub p_value: f64,
    /// Limited-information $\text{RMSEA}_2 = \sqrt{\max(M_2 - \text{df}, 0) / (N \cdot \text{df})}$.
    pub rmsea2: f64,
}

/// ETS Delta effect-size classification for Mantel–Haenszel DIF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EtsDifFlag {
    /// Negligible DIF ($|\Delta_{\text{MH}}| < 1.0$ or non-significant).
    A,
    /// Moderate DIF ($1.0 \le |\Delta_{\text{MH}}| < 1.5$ and significant).
    B,
    /// Large DIF ($|\Delta_{\text{MH}}| \ge 1.5$ and significant).
    C,
}

/// Per-item Mantel–Haenszel Differential Item Functioning (DIF) test result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MantelHaenszelDifRow {
    /// Item index $j$.
    pub item_index: usize,
    /// Mantel–Haenszel common odds ratio $\hat{\alpha}_{\text{MH}}$.
    pub alpha_mh: f64,
    /// ETS delta metric $\Delta_{\text{MH}} = -2.35 \ln \hat{\alpha}_{\text{MH}}$.
    pub delta_mh: f64,
    /// Robins–Breslow–Greenland standard error of $\ln \hat{\alpha}_{\text{MH}}$.
    pub log_alpha_se: f64,
    /// 1-df Mantel–Haenszel $\chi^2_{\text{MH}}$ statistic.
    pub chi2: f64,
    /// Two-sided $\chi^2_1$ p-value.
    pub p_value: f64,
    /// ETS DIF severity flag (`A`, `B`, or `C`).
    pub ets_flag: EtsDifFlag,
}

/// DIF hypothesis family for two-group likelihood-ratio DIF ([`lr_dif`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DifType {
    /// Uniform DIF: frees item intercept(s) $d_j$ in the focal group.
    Uniform,
    /// Non-uniform DIF: tests slope equality conditional on free intercept(s).
    NonUniform,
    /// Omnibus DIF: jointly frees slopes and intercepts $(a_j, d_j)$ in the focal group.
    #[default]
    Omnibus,
}

/// Per-item Thissen et al. (1993) likelihood-ratio DIF test result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LrDifRow {
    /// Item index $j$.
    pub item_index: usize,
    /// Likelihood-ratio statistic $G^2_j = 2(\ell(\mathcal{M}_{1,j}) - \ell(\mathcal{M}_0))$.
    pub g2: f64,
    /// Degrees of freedom $\Delta \text{df}_j$.
    pub df: usize,
    /// Unadjusted $\chi^2_{\Delta \text{df}}$ p-value.
    pub p_value: f64,
    /// Benjamini–Hochberg FDR-adjusted p-value across all tested items.
    pub p_value_adj: f64,
}

/// Fitted Multidimensional IRT model returned by [`MirtModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MirtFit {
    /// Number of latent dimensions $D$.
    pub n_factors: usize,
    /// Number of items $J$.
    pub n_items: usize,
    /// Number of examinees $N$.
    pub n_obs: usize,
    /// Fitted parameters per item ($j = 0, \dots, J - 1$).
    pub items: Vec<MirtItemParams>,
    /// Factor covariance / correlation matrix $\hat{\Sigma}_\theta$ ($D \times D$, unit diagonal).
    #[serde(with = "serde_mat")]
    pub factor_cov: Mat<f64>,
    /// Free loading mask (`true` = estimated, `false` = fixed zero) of shape `(J, D)`.
    pub free_slope_mask: Vec<Vec<bool>>,
    /// Total number of freely estimated parameters $t$.
    pub n_free_params: usize,
    /// Marginal log-likelihood $\ell_{\text{marg}}(\hat{\Psi})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Algorithm used to fit this model.
    pub algorithm: MirtAlgorithm,
    /// Quadrature order per dimension used during EM / scoring.
    pub n_quad: usize,
    /// Whether the estimator converged within tolerance.
    pub converged: bool,
    /// Number of iterations completed.
    pub iterations: usize,
}

/// Multidimensional Item Response Theory entry point.
#[derive(Debug, Clone, Copy)]
pub struct MirtModel;

// ============================================================================
// Internal Item Parameterization, Cancellation-Free Log-Probs & Gradients
// ============================================================================

/// Internal unconstrained parameterization of one item for optimization & SQUAREM.
#[derive(Debug, Clone)]
struct UnconstrainedItem {
    item_type: ItemType,
    n_cat: usize,
    /// Indices of free slope dimensions in `0..D`.
    free_dims: Vec<usize>,
    /// Index of positive-constrained diagonal slope inside `free_dims` (`Some(pos)` for echelon $a_{d,d} > 0$).
    pos_dim_pos: Option<usize>,
    /// Unconstrained vector layout:
    /// - `Rasch1Pl`: `[d]` (slope handled externally)
    /// - `TwoPl`: `[a_free..., d]`
    /// - `ThreePl`: `[a_free..., d, g_logit]`
    /// - `FourPl`: `[a_free..., d, g_logit, h_logit]`
    /// - `Grm`: `[a_free..., delta_1, delta_2..delta_{K-1}]` ($d_k = d_{k-1} - e^{\delta_k}$)
    /// - `Gpcm`: `[a_free..., d_1..d_{K-1}]`
    raw: Vec<f64>,
    /// Fixed shared slope for `Rasch1Pl` (1.0 for Rasch, shared $a > 0$ for 1PL).
    shared_slope: f64,
}

impl UnconstrainedItem {
    fn to_item_params(&self, d_factors: usize) -> MirtItemParams {
        let mut slopes = vec![0.0_f64; d_factors];
        let mut offset = 0usize;
        if self.item_type == ItemType::Rasch1Pl {
            slopes[0] = self.shared_slope;
        } else {
            for (pos, &dim) in self.free_dims.iter().enumerate() {
                let v = self.raw[pos];
                slopes[dim] = if self.pos_dim_pos == Some(pos) {
                    v.clamp(-10.0, 5.0).exp()
                } else {
                    v
                };
            }
            offset = self.free_dims.len();
        }

        let (intercepts, guessing, upper_asymptote) = match self.item_type {
            ItemType::Rasch1Pl | ItemType::TwoPl => (vec![self.raw[offset]], 0.0, 1.0),
            ItemType::ThreePl => {
                let d0 = self.raw[offset];
                let c = expit(self.raw[offset + 1]);
                (vec![d0], c, 1.0)
            }
            ItemType::FourPl => {
                let d0 = self.raw[offset];
                let c = expit(self.raw[offset + 1]);
                let u = c + (1.0 - c) * expit(self.raw[offset + 2]);
                (vec![d0], c, u)
            }
            ItemType::Grm => {
                let m = self.n_cat - 1;
                let mut d = Vec::with_capacity(m);
                let mut cur = self.raw[offset];
                d.push(cur);
                for k in 1..m {
                    let gap = self.raw[offset + k].clamp(-12.0, 6.0).exp();
                    cur -= gap;
                    d.push(cur);
                }
                (d, 0.0, 1.0)
            }
            ItemType::Gpcm => {
                let m = self.n_cat - 1;
                (self.raw[offset..(offset + m)].to_vec(), 0.0, 1.0)
            }
        };

        let difficulty = if d_factors == 1
            && self.n_cat == 2
            && !matches!(self.item_type, ItemType::Grm | ItemType::Gpcm)
            && slopes[0].abs() > 1e-12
        {
            Some(-intercepts[0] / slopes[0])
        } else {
            None
        };

        MirtItemParams {
            item_type: self.item_type,
            n_categories: self.n_cat,
            slopes,
            intercepts,
            guessing,
            upper_asymptote,
            difficulty,
        }
    }
}

/// Evaluate exact cancellation-free category log-probabilities $\ln P_j(c \mid \theta)$ ($c = 0..K_j-1$).
fn eval_item_log_probs(item: &MirtItemParams, theta: &[f64], out: &mut [f64]) {
    let mut a_dot_th = 0.0_f64;
    for (&aj, &th) in item.slopes.iter().zip(theta.iter()) {
        a_dot_th += aj * th;
    }

    match item.item_type {
        ItemType::Rasch1Pl | ItemType::TwoPl => {
            let eta = a_dot_th + item.intercepts[0];
            out[0] = -softplus(eta);
            out[1] = -softplus(-eta);
        }
        ItemType::ThreePl => {
            let eta = a_dot_th + item.intercepts[0];
            let s = expit(eta);
            let p1 = (item.guessing + (1.0 - item.guessing) * s).clamp(1e-15, 1.0 - 1e-15);
            let p0 = ((1.0 - item.guessing) * (1.0 - s)).clamp(1e-15, 1.0 - 1e-15);
            out[0] = p0.ln();
            out[1] = p1.ln();
        }
        ItemType::FourPl => {
            let eta = a_dot_th + item.intercepts[0];
            let s = expit(eta);
            let p1 = (item.guessing + (item.upper_asymptote - item.guessing) * s)
                .clamp(1e-15, 1.0 - 1e-15);
            let p0 = (1.0 - p1).clamp(1e-15, 1.0 - 1e-15);
            out[0] = p0.ln();
            out[1] = p1.ln();
        }
        ItemType::Grm => {
            let k_cat = item.n_categories;
            if k_cat == 2 {
                let eta = a_dot_th + item.intercepts[0];
                out[0] = -softplus(eta);
                out[1] = -softplus(-eta);
            } else {
                let d = &item.intercepts;
                out[0] = -softplus(a_dot_th + d[0]);
                for c in 1..(k_cat - 1) {
                    let eta_c = a_dot_th + d[c - 1];
                    let eta_next = a_dot_th + d[c];
                    // Strictly negative gap = -(d_{c-1} - d_c) < 0 for so_special::log1mexp!
                    let neg_gap = -(d[c - 1] - d[c]).max(1e-15);
                    out[c] = -softplus(-eta_c) - softplus(eta_next) + log1mexp(neg_gap);
                }
                out[k_cat - 1] = -softplus(-(a_dot_th + d[k_cat - 2]));
            }
        }
        ItemType::Gpcm => {
            let k_cat = item.n_categories;
            out[0] = 0.0;
            for c in 1..k_cat {
                out[c] = (c as f64) * a_dot_th + item.intercepts[c - 1];
            }
            let lse = logsumexp(&out[..k_cat]);
            for v in out.iter_mut().take(k_cat) {
                *v -= lse;
            }
        }
    }
}

/// Evaluate exact category probabilities $P_j(c \mid \theta)$ and gradient $\nabla_\theta P_j(c \mid \theta)$
/// ($K_j \times D$) for Fisher information and person MAP/MLE scoring.
fn eval_item_probs_and_dtheta(item: &MirtItemParams, theta: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let k_cat = item.n_categories;
    let d_dim = theta.len();
    let mut log_p = vec![0.0_f64; k_cat];
    eval_item_log_probs(item, theta, &mut log_p);
    let probs: Vec<f64> = log_p.iter().map(|&lp| lp.exp()).collect();

    let mut a_dot_th = 0.0_f64;
    for (&aj, &th) in item.slopes.iter().zip(theta.iter()) {
        a_dot_th += aj * th;
    }

    let mut dp = vec![vec![0.0_f64; d_dim]; k_cat];
    match item.item_type {
        ItemType::Rasch1Pl | ItemType::TwoPl => {
            let eta = a_dot_th + item.intercepts[0];
            let s = expit(eta);
            let ds = s * (1.0 - s);
            for d in 0..d_dim {
                dp[1][d] = ds * item.slopes[d];
                dp[0][d] = -dp[1][d];
            }
        }
        ItemType::ThreePl => {
            let eta = a_dot_th + item.intercepts[0];
            let s = expit(eta);
            let ds = (1.0 - item.guessing) * s * (1.0 - s);
            for d in 0..d_dim {
                dp[1][d] = ds * item.slopes[d];
                dp[0][d] = -dp[1][d];
            }
        }
        ItemType::FourPl => {
            let eta = a_dot_th + item.intercepts[0];
            let s = expit(eta);
            let ds = (item.upper_asymptote - item.guessing) * s * (1.0 - s);
            for d in 0..d_dim {
                dp[1][d] = ds * item.slopes[d];
                dp[0][d] = -dp[1][d];
            }
        }
        ItemType::Grm => {
            // P_c = P*_c - P*_{c+1}, dP*_k / dtheta = P*_k (1 - P*_k) * a_j.
            let m = k_cat - 1;
            let mut dp_star = vec![0.0_f64; m + 2];
            for k in 0..m {
                let s = expit(a_dot_th + item.intercepts[k]);
                dp_star[k + 1] = s * (1.0 - s);
            }
            for c in 0..k_cat {
                let coef = dp_star[c] - dp_star[c + 1];
                for d in 0..d_dim {
                    dp[c][d] = coef * item.slopes[d];
                }
            }
        }
        ItemType::Gpcm => {
            let mut mean_c = 0.0_f64;
            for (c, &pc) in probs.iter().enumerate() {
                mean_c += (c as f64) * pc;
            }
            for (c, &pc) in probs.iter().enumerate() {
                let coef = pc * ((c as f64) - mean_c);
                for d in 0..d_dim {
                    dp[c][d] = coef * item.slopes[d];
                }
            }
        }
    }

    (probs, dp)
}

/// Evaluate exact derivative of $\ln P_j(c \mid \theta; \text{raw})$ wrt unconstrained `raw`
/// for one quadrature node / examinee `(theta, weights_by_cat)`.
fn accumulate_item_grad_at_theta(
    template: &UnconstrainedItem,
    raw: &[f64],
    d_factors: usize,
    theta: &[f64],
    cat_weights: &[f64],
    grad_neg_ll: &mut [f64],
) -> f64 {
    let mut item_work = template.clone();
    item_work.raw = raw.to_vec();
    let params = item_work.to_item_params(d_factors);
    let k_cat = params.n_categories;

    let mut log_p = vec![0.0_f64; k_cat];
    eval_item_log_probs(&params, theta, &mut log_p);

    let mut ll = 0.0_f64;
    let mut w_tot = 0.0_f64;
    for c in 0..k_cat {
        let wc = cat_weights[c];
        if wc > 0.0 {
            ll += wc * log_p[c];
            w_tot += wc;
        }
    }
    if w_tot <= 0.0 {
        return 0.0;
    }

    let mut a_dot_th = 0.0_f64;
    for (&aj, &th) in params.slopes.iter().zip(theta.iter()) {
        a_dot_th += aj * th;
    }
    let off = if template.item_type == ItemType::Rasch1Pl {
        0
    } else {
        template.free_dims.len()
    };

    // Helper: accumulate d(-ll)/d(a_dot_th) into slope gradients (chain rule for exp on pos_dim_pos).
    let mut add_slope_grad = |d_nll_d_adot: f64| {
        if template.item_type != ItemType::Rasch1Pl {
            for (pos, &dim) in template.free_dims.iter().enumerate() {
                let mult = if template.pos_dim_pos == Some(pos) {
                    params.slopes[dim]
                } else {
                    1.0
                };
                grad_neg_ll[pos] += d_nll_d_adot * theta[dim] * mult;
            }
        }
    };

    match template.item_type {
        ItemType::Rasch1Pl | ItemType::TwoPl => {
            let eta = a_dot_th + params.intercepts[0];
            let s = expit(eta);
            // d(-ll)/d(eta) = w_tot * s - w_1.
            let d_eta = w_tot * s - cat_weights[1];
            add_slope_grad(d_eta);
            grad_neg_ll[off] += d_eta;
        }
        ItemType::ThreePl => {
            let eta = a_dot_th + params.intercepts[0];
            let s = expit(eta);
            let c = params.guessing;
            let p1 = (c + (1.0 - c) * s).clamp(1e-15, 1.0 - 1e-15);
            let w0 = cat_weights[0];
            let w1 = cat_weights[1];
            // d ll / d eta = w1 * (1-c) s(1-s) / p1 - w0 * s.
            let dll_deta = w1 * (1.0 - c) * s * (1.0 - s) / p1 - w0 * s;
            // d ll / d g = (w1 * (1-s)/p1 - w0 / (1-c)) * c(1-c) = w1 * c(1-c)(1-s)/p1 - w0 * c.
            let dll_dg = w1 * c * (1.0 - c) * (1.0 - s) / p1 - w0 * c;
            add_slope_grad(-dll_deta);
            grad_neg_ll[off] -= dll_deta;
            grad_neg_ll[off + 1] -= dll_dg;
        }
        ItemType::FourPl => {
            let eta = a_dot_th + params.intercepts[0];
            let s = expit(eta);
            let c = params.guessing;
            let sh = expit(raw[off + 2]);
            let u = params.upper_asymptote;
            let p1 = (c + (u - c) * s).clamp(1e-15, 1.0 - 1e-15);
            let p0 = (1.0 - p1).clamp(1e-15, 1.0 - 1e-15);
            let w0 = cat_weights[0];
            let w1 = cat_weights[1];
            let factor = w1 / p1 - w0 / p0;
            let dp1_deta = (u - c) * s * (1.0 - s);
            // dc/dg = c(1-c), du/dg = (1 - sh) * c(1-c) => dp1/dg = c(1-c)*(1 - s + s*(1 - sh))?
            // Wait: p1 = c + (1-c)*sh*s = c*(1 - sh*s) + sh*s => dp1/dc = 1 - sh*s!
            let dp1_dg = (1.0 - sh * s) * c * (1.0 - c);
            // dp1/dh = (1 - c) * s * sh * (1 - sh).
            let dp1_dh = (1.0 - c) * s * sh * (1.0 - sh);
            add_slope_grad(-factor * dp1_deta);
            grad_neg_ll[off] -= factor * dp1_deta;
            grad_neg_ll[off + 1] -= factor * dp1_dg;
            grad_neg_ll[off + 2] -= factor * dp1_dh;
        }
        ItemType::Grm => {
            let m = k_cat - 1;
            let d = &params.intercepts;
            let mut p_star = vec![0.0_f64; m + 2];
            let mut dp_star = vec![0.0_f64; m + 2];
            p_star[0] = 1.0;
            p_star[m + 1] = 0.0;
            for k in 0..m {
                let s = expit(a_dot_th + d[k]);
                p_star[k + 1] = s;
                dp_star[k + 1] = s * (1.0 - s);
            }
            let mut dll_d_adot = 0.0_f64;
            let mut dll_d_dk = vec![0.0_f64; m];
            for c in 0..k_cat {
                let wc = cat_weights[c];
                if wc <= 0.0 {
                    continue;
                }
                let pc = log_p[c].exp().max(1e-15);
                let ratio = wc / pc;
                dll_d_adot += ratio * (dp_star[c] - dp_star[c + 1]);
                if c >= 1 {
                    dll_d_dk[c - 1] += ratio * dp_star[c];
                }
                if c < m {
                    dll_d_dk[c] -= ratio * dp_star[c + 1];
                }
            }
            add_slope_grad(-dll_d_adot);
            // Chain rule for d_0 = delta_0, d_k = delta_0 - sum_{l=1..=k} exp(delta_l):
            // d ll / d delta_0 = sum_{k=0..m} d ll / d d_k;
            // d ll / d delta_l = -exp(delta_l) * sum_{k=l..m} d ll / d d_k (for l >= 1).
            let mut suffix = 0.0_f64;
            for l in (1..m).rev() {
                suffix += dll_d_dk[l];
                let gap = raw[off + l].clamp(-12.0, 6.0).exp();
                grad_neg_ll[off + l] += gap * suffix;
            }
            suffix += dll_d_dk[0];
            grad_neg_ll[off] -= suffix;
        }
        ItemType::Gpcm => {
            let mut probs = vec![0.0_f64; k_cat];
            let mut mean_c = 0.0_f64;
            let mut obs_c = 0.0_f64;
            for c in 0..k_cat {
                probs[c] = log_p[c].exp();
                mean_c += (c as f64) * probs[c];
                obs_c += (c as f64) * cat_weights[c];
            }
            let d_nll_adot = w_tot * mean_c - obs_c;
            add_slope_grad(d_nll_adot);
            for c in 1..k_cat {
                grad_neg_ll[off + (c - 1)] += w_tot * probs[c] - cat_weights[c];
            }
        }
    }

    ll
}

/// L-BFGS objective for per-item M-step over the Q-node quadrature table $\bar{R}_{j,c,g}$.
struct ItemMStepObj<'a> {
    template: &'a UnconstrainedItem,
    d_factors: usize,
    nodes: &'a [Vec<f64>],
    /// Flattened `r_bar[g * K_j + c]` of length `Q * K_j`.
    r_bar: &'a [f64],
    guessing_prior: Option<(f64, f64)>,
}

impl ItemMStepObj<'_> {
    fn prior_nll_and_grad(&self, raw: &[f64], mut grad: Option<&mut [f64]>) -> f64 {
        let mut pen = 0.0_f64;
        // Mild ridge regularization on extreme slopes/intercepts preventing complete separation.
        for (idx, &v) in raw.iter().enumerate() {
            let w = 1e-4;
            pen += 0.5 * w * v * v;
            if let Some(ref mut g) = grad {
                g[idx] += w * v;
            }
        }
        if matches!(
            self.template.item_type,
            ItemType::ThreePl | ItemType::FourPl
        ) && let Some((mu_g, sd_g)) = self.guessing_prior
        {
            let g_idx = self.template.free_dims.len() + 1;
            let inv_v = 1.0 / (sd_g * sd_g);
            let diff = raw[g_idx] - mu_g;
            pen += 0.5 * diff * diff * inv_v;
            if let Some(ref mut g) = grad {
                g[g_idx] += diff * inv_v;
            }
            if self.template.item_type == ItemType::FourPl {
                let h_idx = g_idx + 1;
                let diff_h = raw[h_idx] - 2.5;
                pen += 0.5 * diff_h * diff_h * 0.25;
                if let Some(ref mut g) = grad {
                    g[h_idx] += diff_h * 0.25;
                }
            }
        }
        pen
    }
}

impl ScalarObjective for ItemMStepObj<'_> {
    fn value(&self, raw: &[f64]) -> SoResult<f64> {
        let mut item_work = self.template.clone();
        item_work.raw = raw.to_vec();
        let params = item_work.to_item_params(self.d_factors);
        let k_cat = params.n_categories;
        let mut log_p = vec![0.0_f64; k_cat];
        let mut ll = NeumaierSum::new();
        for (g, theta) in self.nodes.iter().enumerate() {
            eval_item_log_probs(&params, theta, &mut log_p);
            let base = g * k_cat;
            for c in 0..k_cat {
                let w = self.r_bar[base + c];
                if w > 0.0 {
                    ll.add(w * log_p[c]);
                }
            }
        }
        Ok(-ll.sum() + self.prior_nll_and_grad(raw, None))
    }
}

impl DiffObjective for ItemMStepObj<'_> {
    fn value_and_grad(&self, raw: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        grad.fill(0.0);
        let k_cat = self.template.n_cat;
        let mut ll = NeumaierSum::new();
        for (g, theta) in self.nodes.iter().enumerate() {
            let slice = &self.r_bar[(g * k_cat)..((g + 1) * k_cat)];
            ll.add(accumulate_item_grad_at_theta(
                self.template,
                raw,
                self.d_factors,
                theta,
                slice,
                grad,
            ));
        }
        let pen = self.prior_nll_and_grad(raw, Some(grad));
        Ok(-ll.sum() + pen)
    }
}

/// Tensor-product Gauss–Hermite quadrature grid `(nodes, weights, log_weights)`.
type GhqGrid = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);

/// Parsed integer response rows, category counts, and compressed unique patterns.
type ParsedResponses = (Vec<Vec<i32>>, Vec<usize>, Vec<ResponsePattern>);

/// MHRM internal fit output `(items, factor_cov, converged, iterations)`.
type MhrmFitResult = (Vec<UnconstrainedItem>, Mat<f64>, bool, usize);

/// Maydeu-Olivares M2 moment evaluation `(pi_hat, z_g, p_grid)`.
type M2MomentsEval = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>);

/// Build $Q = q^D$ tensor-product standard-normal Gauss–Hermite grid `(xi_g, log_pi_g)` and
/// transform by Cholesky factor `L` of $\Sigma_\theta$: $\theta_g = L \xi_g$.
fn build_ghq_grid(
    d_factors: usize,
    q_per_dim: usize,
    sigma_theta: MatRef<'_, f64>,
) -> SoResult<GhqGrid> {
    let (gh_x, gh_w) = gauss_hermite_nodes_weights(q_per_dim);
    let sqrt2 = 2.0_f64.sqrt();
    let inv_sqrt_pi = 1.0 / PI.sqrt();
    let z1: Vec<f64> = gh_x.iter().map(|&x| sqrt2 * x).collect();
    let w1: Vec<f64> = gh_w.iter().map(|&w| w * inv_sqrt_pi).collect();
    let lw1: Vec<f64> = w1.iter().map(|&w| w.max(1e-300).ln()).collect();

    let chol = CholeskySolver::factor(sigma_theta)?;
    let l_mat = chol.lower_factor();

    let q_total = q_per_dim.pow(d_factors as u32);
    let mut nodes = Vec::with_capacity(q_total);
    let mut weights = Vec::with_capacity(q_total);
    let mut log_weights = Vec::with_capacity(q_total);

    let mut xi = vec![0.0_f64; d_factors];
    for flat in 0..q_total {
        let mut rem = flat;
        let mut w_prod = 1.0_f64;
        let mut lw_sum = 0.0_f64;
        for d in (0..d_factors).rev() {
            let k = rem % q_per_dim;
            rem /= q_per_dim;
            xi[d] = z1[k];
            w_prod *= w1[k];
            lw_sum += lw1[k];
        }
        let mut theta = vec![0.0_f64; d_factors];
        for r in 0..d_factors {
            let mut s = 0.0_f64;
            for c in 0..=r {
                s += l_mat[(r, c)] * xi[c];
            }
            theta[r] = s;
        }
        nodes.push(theta);
        weights.push(w_prod);
        log_weights.push(lw_sum);
    }

    Ok((nodes, weights, log_weights))
}

/// Unique response pattern compressed from the $N \times J$ response matrix (`-1` = missing).
struct ResponsePattern {
    resp: Vec<i32>,
    count: f64,
}

/// Parse and validate response matrix (`0..K_j-1` or `NaN` for missing), returning integer rows
/// (`-1` = missing), category counts $K_j$, and compressed unique patterns.
fn parse_responses(responses: MatRef<'_, f64>) -> SoResult<ParsedResponses> {
    let n = responses.nrows();
    let j_cnt = responses.ncols();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "MirtModel responses".to_owned(),
            required: 2,
            actual: n,
        });
    }
    if j_cnt == 0 {
        return Err(SoError::InvalidInput(
            "MirtModel requires at least 1 item column".to_owned(),
        ));
    }

    let mut rows = vec![vec![-1_i32; j_cnt]; n];
    let mut max_cat = vec![0_i32; j_cnt];
    let mut has_obs = vec![false; j_cnt];

    for i in 0..n {
        let mut row_obs = 0usize;
        for j in 0..j_cnt {
            let v = responses[(i, j)];
            if v.is_nan() {
                rows[i][j] = -1;
            } else {
                if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                    return Err(SoError::InvalidInput(format!(
                        "MirtModel response at ({i}, {j}) must be non-negative integer or NaN, got {v}"
                    )));
                }
                let code = v.round() as i32;
                rows[i][j] = code;
                if code > max_cat[j] {
                    max_cat[j] = code;
                }
                has_obs[j] = true;
                row_obs += 1;
            }
        }
        if row_obs == 0 {
            return Err(SoError::InvalidInput(format!(
                "MirtModel rejected all-NaN examinee at row {i}"
            )));
        }
    }

    let mut n_cats = Vec::with_capacity(j_cnt);
    for j in 0..j_cnt {
        if !has_obs[j] || max_cat[j] < 1 {
            return Err(SoError::InvalidInput(format!(
                "MirtModel item {j} must have at least 2 observed categories (0..K_j-1)"
            )));
        }
        n_cats.push((max_cat[j] + 1) as usize);
    }

    let mut pat_map: BTreeMap<Vec<i32>, usize> = BTreeMap::new();
    for row in &rows {
        *pat_map.entry(row.clone()).or_insert(0) += 1;
    }
    let patterns: Vec<ResponsePattern> = pat_map
        .into_iter()
        .map(|(resp, cnt)| ResponsePattern {
            resp,
            count: cnt as f64,
        })
        .collect();

    Ok((rows, n_cats, patterns))
}

/// Evaluate marginal log-likelihood and accumulate posterior table $\bar{R}_{j,c,g}$ + posterior
/// latent second moment $\sum_u \sum_g r_{ug} \theta_g \theta_g^\top$ across compressed patterns.
fn e_step_tables(
    items: &[MirtItemParams],
    patterns: &[ResponsePattern],
    nodes: &[Vec<f64>],
    log_weights: &[f64],
    d_factors: usize,
) -> (f64, Vec<Vec<f64>>, Mat<f64>) {
    let j_cnt = items.len();
    let q_tot = nodes.len();

    // Precompute log P_j(c | theta_g) for every item j and node g.
    let item_log_p: Vec<Vec<f64>> = (0..j_cnt)
        .map(|j| {
            let k_cat = items[j].n_categories;
            let mut tbl = vec![0.0_f64; q_tot * k_cat];
            for (g, th) in nodes.iter().enumerate() {
                eval_item_log_probs(&items[j], th, &mut tbl[(g * k_cat)..((g + 1) * k_cat)]);
            }
            tbl
        })
        .collect();

    let n_cats: Vec<usize> = items.iter().map(|it| it.n_categories).collect();

    // Parallel E-step fold over unique response patterns.
    let (total_ll, r_bars, sec_mom_flat) = patterns
        .par_iter()
        .fold(
            || {
                let rb: Vec<Vec<f64>> = n_cats.iter().map(|&k| vec![0.0_f64; q_tot * k]).collect();
                (0.0_f64, rb, vec![0.0_f64; d_factors * d_factors])
            },
            |(mut acc_ll, mut acc_rb, mut acc_sm), pat| {
                let mut log_post = vec![0.0_f64; q_tot];
                for g in 0..q_tot {
                    let mut s = log_weights[g];
                    for (j, &y) in pat.resp.iter().enumerate() {
                        if y >= 0 {
                            let k_cat = n_cats[j];
                            s += item_log_p[j][g * k_cat + (y as usize)];
                        }
                    }
                    log_post[g] = s;
                }
                let lse = logsumexp(&log_post);
                acc_ll += pat.count * lse;
                for g in 0..q_tot {
                    let r_ug = pat.count * (log_post[g] - lse).exp();
                    if r_ug > 0.0 {
                        for (j, &y) in pat.resp.iter().enumerate() {
                            if y >= 0 {
                                let k_cat = n_cats[j];
                                acc_rb[j][g * k_cat + (y as usize)] += r_ug;
                            }
                        }
                        let th = &nodes[g];
                        for a in 0..d_factors {
                            for b in 0..d_factors {
                                acc_sm[a * d_factors + b] += r_ug * th[a] * th[b];
                            }
                        }
                    }
                }
                (acc_ll, acc_rb, acc_sm)
            },
        )
        .reduce(
            || {
                let rb: Vec<Vec<f64>> = n_cats.iter().map(|&k| vec![0.0_f64; q_tot * k]).collect();
                (0.0_f64, rb, vec![0.0_f64; d_factors * d_factors])
            },
            |(ll_a, mut rb_a, mut sm_a), (ll_b, rb_b, sm_b)| {
                for (a_vec, b_vec) in rb_a.iter_mut().zip(rb_b.iter()) {
                    for (dst, &src) in a_vec.iter_mut().zip(b_vec.iter()) {
                        *dst += src;
                    }
                }
                for (dst, &src) in sm_a.iter_mut().zip(sm_b.iter()) {
                    *dst += src;
                }
                (ll_a + ll_b, rb_a, sm_a)
            },
        );

    let mut sec_mom = Mat::<f64>::zeros(d_factors, d_factors);
    for a in 0..d_factors {
        for b in 0..d_factors {
            sec_mom[(a, b)] = sec_mom_flat[a * d_factors + b];
        }
    }
    (total_ll, r_bars, sec_mom)
}

/// Evaluate marginal log-likelihood only (for SQUAREM monotonicity check).
fn eval_marginal_ll(
    items: &[MirtItemParams],
    patterns: &[ResponsePattern],
    nodes: &[Vec<f64>],
    log_weights: &[f64],
) -> f64 {
    let j_cnt = items.len();
    let q_tot = nodes.len();
    let n_cats: Vec<usize> = items.iter().map(|it| it.n_categories).collect();
    let item_log_p: Vec<Vec<f64>> = (0..j_cnt)
        .map(|j| {
            let k_cat = n_cats[j];
            let mut tbl = vec![0.0_f64; q_tot * k_cat];
            for (g, th) in nodes.iter().enumerate() {
                eval_item_log_probs(&items[j], th, &mut tbl[(g * k_cat)..((g + 1) * k_cat)]);
            }
            tbl
        })
        .collect();

    patterns
        .par_iter()
        .map(|pat| {
            let mut lp = vec![0.0_f64; q_tot];
            for g in 0..q_tot {
                let mut s = log_weights[g];
                for (j, &y) in pat.resp.iter().enumerate() {
                    if y >= 0 {
                        s += item_log_p[j][g * n_cats[j] + (y as usize)];
                    }
                }
                lp[g] = s;
            }
            pat.count * logsumexp(&lp)
        })
        .sum()
}

/// Project posterior latent covariance to unit-diagonal correlation matrix and validate strict SPD.
fn normalize_corr_spd(raw_cov: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let d = raw_cov.nrows();
    let mut corr = Mat::<f64>::identity(d, d);
    let mut sds = vec![1.0_f64; d];
    for i in 0..d {
        let v = raw_cov[(i, i)];
        if !v.is_finite() || v <= 1e-10 {
            return None;
        }
        sds[i] = v.sqrt();
    }
    for i in 0..d {
        for j in 0..i {
            let c = raw_cov[(i, j)] / (sds[i] * sds[j]);
            if !c.is_finite() || c.abs() >= 0.995 {
                return None;
            }
            corr[(i, j)] = c;
            corr[(j, i)] = c;
        }
    }
    let _ = symmetrize(&mut corr);
    if CholeskySolver::factor(corr.as_ref()).is_err() {
        return None;
    }
    let eig = SymEigSolver::factor(corr.as_ref()).ok()?;
    let min_ev = eig
        .eigenvalues()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if min_ev > 1e-4 { Some(corr) } else { None }
}

/// Check that a SQUAREM-proposed correlation matrix has unit diagonal, finite entries, and strict SPD.
fn check_strict_spd_unit_corr(corr: MatRef<'_, f64>) -> bool {
    let d = corr.nrows();
    for i in 0..d {
        if (corr[(i, i)] - 1.0).abs() > 1e-12 {
            return false;
        }
        for j in 0..d {
            if !corr[(i, j)].is_finite() {
                return false;
            }
            if i != j && corr[(i, j)].abs() >= 0.995 {
                return false;
            }
        }
    }
    if CholeskySolver::factor(corr).is_err() {
        return false;
    }
    SymEigSolver::factor(corr).is_ok_and(|eig| {
        eig.eigenvalues()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            > 1e-4
    })
}

/// Initialize unconstrained item templates from response frequencies and factor mask.
fn initialize_items(
    rows: &[Vec<i32>],
    n_cats: &[usize],
    item_types: &[ItemType],
    free_mask: &[Vec<bool>],
    exploratory: bool,
    config: &MirtConfig,
) -> Vec<UnconstrainedItem> {
    let j_cnt = n_cats.len();
    let d_factors = config.n_factors;
    let mut items = Vec::with_capacity(j_cnt);

    for j in 0..j_cnt {
        let k_cat = n_cats[j];
        let itype = item_types[j];
        let mut counts = vec![0usize; k_cat];
        let mut n_obs_j = 0usize;
        for row in rows {
            if row[j] >= 0 {
                counts[row[j] as usize] += 1;
                n_obs_j += 1;
            }
        }
        let free_dims: Vec<usize> = if itype == ItemType::Rasch1Pl {
            Vec::new()
        } else {
            (0..d_factors).filter(|&d| free_mask[j][d]).collect()
        };
        let pos_dim_pos = if exploratory && itype != ItemType::Rasch1Pl && j < d_factors {
            free_dims.iter().position(|&d| d == j)
        } else {
            None
        };

        let mut raw = Vec::new();
        for (pos, _) in free_dims.iter().enumerate() {
            if pos_dim_pos == Some(pos) {
                raw.push(0.0); // exp(0) = 1.0
            } else {
                raw.push(if pos == 0 { 1.0 } else { 0.25 });
            }
        }

        match itype {
            ItemType::Rasch1Pl | ItemType::TwoPl => {
                let p1 = ((counts[1] as f64) + 0.5) / ((n_obs_j as f64) + 1.0);
                raw.push(logit(p1.clamp(0.02, 0.98)));
            }
            ItemType::ThreePl => {
                let p1 = ((counts[1] as f64) + 0.5) / ((n_obs_j as f64) + 1.0);
                raw.push(logit(p1.clamp(0.05, 0.95)));
                raw.push(config.guessing_prior.map_or(-1.5, |(m, _)| m));
            }
            ItemType::FourPl => {
                let p1 = ((counts[1] as f64) + 0.5) / ((n_obs_j as f64) + 1.0);
                raw.push(logit(p1.clamp(0.05, 0.95)));
                raw.push(config.guessing_prior.map_or(-1.5, |(m, _)| m));
                raw.push(2.5); // upper asymptote ~ 0.93
            }
            ItemType::Grm => {
                let m = k_cat - 1;
                let mut cum_above = vec![0.0_f64; m];
                let mut above = 0usize;
                for c in (1..k_cat).rev() {
                    above += counts[c];
                    cum_above[c - 1] = ((above as f64) + 0.5) / ((n_obs_j as f64) + 1.0);
                }
                let d0 = logit(cum_above[0].clamp(0.02, 0.98));
                raw.push(d0);
                let mut prev = d0;
                for &p_ab in &cum_above[1..m] {
                    let dk = logit(p_ab.clamp(0.02, 0.98));
                    let gap = (prev - dk).max(0.2);
                    raw.push(gap.ln());
                    prev -= gap;
                }
            }
            ItemType::Gpcm => {
                let m = k_cat - 1;
                for c in 1..=m {
                    let ratio = ((counts[c] as f64) + 0.5) / ((counts[0] as f64) + 0.5);
                    raw.push(ratio.ln().clamp(-4.0, 4.0));
                }
            }
        }

        items.push(UnconstrainedItem {
            item_type: itype,
            n_cat: k_cat,
            free_dims,
            pos_dim_pos,
            raw,
            shared_slope: 1.0,
        });
    }
    items
}

/// Flatten all free parameters (item unconstrained vectors + optional shared 1PL slope +
/// optional lower-triangular factor correlations) for SQUAREM acceleration.
fn pack_mirt_state(
    items: &[UnconstrainedItem],
    sigma_theta: MatRef<'_, f64>,
    estimate_cov: bool,
    shared_1pl: bool,
) -> Vec<f64> {
    let mut out = Vec::new();
    for it in items {
        out.extend_from_slice(&it.raw);
    }
    if shared_1pl {
        out.push(items[0].shared_slope.max(1e-6).ln());
    }
    if estimate_cov {
        let d = sigma_theta.nrows();
        for i in 1..d {
            for j in 0..i {
                out.push(sigma_theta[(i, j)]);
            }
        }
    }
    out
}

/// Unpack SQUAREM vector back into `(items, sigma_theta)`, verifying strict SPD on `sigma_theta`.
fn unpack_mirt_state(
    vec: &[f64],
    template: &[UnconstrainedItem],
    d_factors: usize,
    estimate_cov: bool,
    shared_1pl: bool,
) -> Option<(Vec<UnconstrainedItem>, Mat<f64>)> {
    let mut items = template.to_vec();
    let mut pos = 0usize;
    for it in &mut items {
        let len = it.raw.len();
        for k in 0..len {
            let v = vec[pos + k];
            if !v.is_finite() || v.abs() > 25.0 {
                return None;
            }
            it.raw[k] = v;
        }
        pos += len;
    }
    if shared_1pl {
        let log_a = vec[pos];
        if !log_a.is_finite() || log_a.abs() > 6.0 {
            return None;
        }
        let a = log_a.exp();
        for it in &mut items {
            if it.item_type == ItemType::Rasch1Pl {
                it.shared_slope = a;
            }
        }
        pos += 1;
    }
    let mut sigma = Mat::<f64>::identity(d_factors, d_factors);
    if estimate_cov {
        for i in 1..d_factors {
            for j in 0..i {
                let c = vec[pos];
                sigma[(i, j)] = c;
                sigma[(j, i)] = c;
                pos += 1;
            }
        }
        if !check_strict_spd_unit_corr(sigma.as_ref()) {
            return None;
        }
    }
    Some((items, sigma))
}

/// Perform one complete Bock–Aitkin EM step `(E-step + parallel per-item M-step + optional Sigma_theta)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal Bock-Aitkin EM step sharing quadrature grid and config flags"
)]
fn run_em_step(
    items: &[UnconstrainedItem],
    sigma_theta: MatRef<'_, f64>,
    patterns: &[ResponsePattern],
    d_factors: usize,
    q_per_dim: usize,
    estimate_cov: bool,
    shared_1pl: bool,
    n_obs: usize,
    config: &MirtConfig,
) -> SoResult<(Vec<UnconstrainedItem>, Mat<f64>, f64)> {
    let (nodes, _, log_weights) = build_ghq_grid(d_factors, q_per_dim, sigma_theta)?;
    let params_cur: Vec<MirtItemParams> = items
        .iter()
        .map(|it| it.to_item_params(d_factors))
        .collect();

    let (ll, r_bars, sec_mom) =
        e_step_tables(&params_cur, patterns, &nodes, &log_weights, d_factors);

    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: 25,
            grad_tol: 1e-6,
            f_tol: 1e-12,
            x_tol: 1e-10,
        },
        memory: 8,
        ..LbfgsConfig::default()
    };

    let mut next_items: Vec<UnconstrainedItem> = items
        .par_iter()
        .zip(r_bars.par_iter())
        .map(|(it, r_bar)| -> SoResult<UnconstrainedItem> {
            let obj = ItemMStepObj {
                template: it,
                d_factors,
                nodes: &nodes,
                r_bar,
                guessing_prior: config.guessing_prior,
            };
            let opt = minimize_lbfgs(&obj, &it.raw, &lbfgs_cfg)?;
            let mut updated = it.clone();
            updated.raw = opt.x;
            Ok(updated)
        })
        .collect::<SoResult<Vec<_>>>()?;

    // Update shared 1PL slope if requested.
    if shared_1pl {
        let log_a0 = next_items[0].shared_slope.max(1e-6).ln();
        let eval_shared_nll = |log_a: f64| -> f64 {
            let a = log_a.clamp(-6.0, 4.0).exp();
            let mut total = NeumaierSum::new();
            for (j, it) in next_items.iter().enumerate() {
                if it.item_type == ItemType::Rasch1Pl {
                    let d0 = it.raw[0];
                    let rb = &r_bars[j];
                    for (g, th) in nodes.iter().enumerate() {
                        let eta = a * th[0] + d0;
                        let w0 = rb[2 * g];
                        let w1 = rb[2 * g + 1];
                        if w0 > 0.0 {
                            total.add(-w0 * softplus(eta));
                        }
                        if w1 > 0.0 {
                            total.add(-w1 * softplus(-eta));
                        }
                    }
                }
            }
            -total.sum() + 0.5e-4 * log_a * log_a
        };
        if let Ok((opt_la, _)) = so_optim::brent_min(
            eval_shared_nll,
            (log_a0 - 1.5).max(-4.0),
            (log_a0 + 1.5).min(3.5),
            1e-6,
            40,
        ) {
            let a_new = opt_la.exp();
            for it in &mut next_items {
                if it.item_type == ItemType::Rasch1Pl {
                    it.shared_slope = a_new;
                }
            }
        }
    }

    let next_sigma = if estimate_cov && d_factors >= 2 {
        let mut cov_post = sec_mom;
        let inv_n = 1.0 / (n_obs as f64);
        for a in 0..d_factors {
            for b in 0..d_factors {
                cov_post[(a, b)] *= inv_n;
            }
        }
        normalize_corr_spd(cov_post.as_ref()).unwrap_or_else(|| sigma_theta.to_owned_mat())
    } else {
        sigma_theta.to_owned_mat()
    };

    Ok((next_items, next_sigma, ll))
}

/// Cai (2010) Metropolis–Hastings Robbins–Monro estimator for arbitrary dimension $D \ge 1$.
fn fit_mhrm(
    rows: &[Vec<i32>],
    mut items: Vec<UnconstrainedItem>,
    mut sigma_theta: Mat<f64>,
    d_factors: usize,
    estimate_cov: bool,
    config: &MirtConfig,
) -> SoResult<MhrmFitResult> {
    let n = rows.len();
    let j_cnt = items.len();
    let total_steps = config.mhrm_burnin + config.mhrm_iter;
    let avg_start = total_steps.saturating_sub(config.mhrm_avg.max(1));

    let mut thetas = vec![vec![0.0_f64; d_factors]; n];
    let mut prop_sd = 2.38 / (d_factors as f64).sqrt();

    // Per-item running information matrices Gamma_j.
    let mut gamma_mats: Vec<Mat<f64>> = items
        .iter()
        .map(|it| Mat::<f64>::identity(it.raw.len(), it.raw.len()))
        .collect();

    // Polyak-Ruppert accumulators.
    let mut avg_raw: Vec<Vec<f64>> = items.iter().map(|it| vec![0.0_f64; it.raw.len()]).collect();
    let mut avg_sigma = Mat::<f64>::zeros(d_factors, d_factors);
    let mut avg_count = 0usize;

    for step in 0..total_steps {
        let params_cur: Vec<MirtItemParams> = items
            .iter()
            .map(|it| it.to_item_params(d_factors))
            .collect();
        let chol_sig = CholeskySolver::factor(sigma_theta.as_ref())?;
        let sig_inv = chol_sig.inverse()?;

        // 1. Parallel MH sampling for every examinee i = 0..N-1.
        let mh_out: Vec<(Vec<f64>, usize)> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut rng = SoRng::replicate_stream(config.seed, step as u64, i as u64);
                let mut th = thetas[i].clone();
                let mut prop = vec![0.0_f64; d_factors];
                let mut lp_buf = Vec::new();
                let eval_log_post = |t_vec: &[f64], buf: &mut Vec<f64>| -> f64 {
                    let mut quad = 0.0_f64;
                    for a in 0..d_factors {
                        for b in 0..d_factors {
                            quad += t_vec[a] * sig_inv[(a, b)] * t_vec[b];
                        }
                    }
                    let mut lp = -0.5 * quad;
                    for (j, &y) in rows[i].iter().enumerate() {
                        if y >= 0 {
                            let k = params_cur[j].n_categories;
                            if buf.len() < k {
                                buf.resize(k, 0.0);
                            }
                            eval_item_log_probs(&params_cur[j], t_vec, &mut buf[..k]);
                            lp += buf[y as usize];
                        }
                    }
                    lp
                };
                let mut cur_lp = eval_log_post(&th, &mut lp_buf);
                let mut accepts = 0usize;
                for _ in 0..5 {
                    for d in 0..d_factors {
                        prop[d] = th[d] + prop_sd * rng.standard_normal();
                    }
                    let prop_lp = eval_log_post(&prop, &mut lp_buf);
                    if prop_lp.is_finite()
                        && (prop_lp >= cur_lp || rng.next_f64_open01().ln() < prop_lp - cur_lp)
                    {
                        th.copy_from_slice(&prop);
                        cur_lp = prop_lp;
                        accepts += 1;
                    }
                }
                (th, accepts)
            })
            .collect();

        let mut total_acc = 0usize;
        for (i, (th, acc)) in mh_out.into_iter().enumerate() {
            thetas[i] = th;
            total_acc += acc;
        }
        if step < config.mhrm_burnin {
            let acc_rate = (total_acc as f64) / ((5 * n) as f64);
            if acc_rate > 0.40 {
                prop_sd = (prop_sd * 1.05).min(4.0);
            } else if acc_rate < 0.20 {
                prop_sd = (prop_sd * 0.95).max(0.1);
            }
        }

        // Robbins-Monro gain sequence.
        let gain = if step < config.mhrm_burnin {
            0.25 / ((step + 1) as f64).powf(0.5)
        } else {
            let k_eff = (step - config.mhrm_burnin + 1) as f64;
            k_eff.powf(-config.mhrm_step_power)
        };

        // 2. Parallel per-item complete-data score & outer-product information update.
        let updates: Vec<(Vec<f64>, Mat<f64>)> = (0..j_cnt)
            .into_par_iter()
            .map(|j| -> SoResult<(Vec<f64>, Mat<f64>)> {
                let it = &items[j];
                let dim = it.raw.len();
                let k_cat = it.n_cat;
                let mut g_tot = vec![0.0_f64; dim];
                let mut h_comp = Mat::<f64>::zeros(dim, dim);
                let mut g_i = vec![0.0_f64; dim];
                let mut w_cat = vec![0.0_f64; k_cat];

                for i in 0..n {
                    let y = rows[i][j];
                    if y < 0 {
                        continue;
                    }
                    w_cat.fill(0.0);
                    w_cat[y as usize] = 1.0;
                    g_i.fill(0.0);
                    let _ = accumulate_item_grad_at_theta(
                        it, &it.raw, d_factors, &thetas[i], &w_cat, &mut g_i,
                    );
                    // `accumulate_item_grad_at_theta` computes grad(-ll); negate for ascent score.
                    for a in 0..dim {
                        let sa = -g_i[a];
                        g_tot[a] += sa;
                        for b in 0..=a {
                            h_comp[(a, b)] += sa * (-g_i[b]);
                        }
                    }
                }
                // Prior score & curvature.
                for a in 0..dim {
                    g_tot[a] -= 1e-4 * it.raw[a];
                    h_comp[(a, a)] += 1e-4;
                }
                if matches!(it.item_type, ItemType::ThreePl | ItemType::FourPl)
                    && let Some((mu_g, sd_g)) = config.guessing_prior
                {
                    let g_idx = it.free_dims.len() + 1;
                    let inv_v = 1.0 / (sd_g * sd_g);
                    g_tot[g_idx] -= (it.raw[g_idx] - mu_g) * inv_v;
                    h_comp[(g_idx, g_idx)] += inv_v;
                }

                let mut gamma_new = gamma_mats[j].clone();
                let reg_scale = 1e-4 * (n as f64);
                for a in 0..dim {
                    for b in 0..=a {
                        let h_ab = h_comp[(a, b)] + if a == b { reg_scale } else { 0.0 };
                        let val = gamma_new[(a, b)] + gain * (h_ab - gamma_new[(a, b)]);
                        gamma_new[(a, b)] = val;
                        gamma_new[(b, a)] = val;
                    }
                }
                symmetrize(&mut gamma_new)?;

                let g_inv = invert_symmetric_safe(gamma_new.as_ref())?;
                let dir = mat_vec_mul(g_inv.as_ref(), &g_tot)?;
                let mut raw_new = it.raw.clone();
                for a in 0..dim {
                    let delta = (gain * dir[a]).clamp(-0.5, 0.5);
                    raw_new[a] = (raw_new[a] + delta).clamp(-10.0, 10.0);
                }
                Ok((raw_new, gamma_new))
            })
            .collect::<SoResult<Vec<_>>>()?;

        for (j, (raw_new, g_new)) in updates.into_iter().enumerate() {
            items[j].raw = raw_new;
            gamma_mats[j] = g_new;
        }

        if estimate_cov && d_factors >= 2 {
            let mut emp_cov = Mat::<f64>::zeros(d_factors, d_factors);
            let inv_n = 1.0 / (n as f64);
            for th in &thetas {
                for a in 0..d_factors {
                    for b in 0..d_factors {
                        emp_cov[(a, b)] += th[a] * th[b] * inv_n;
                    }
                }
            }
            if let Some(target) = normalize_corr_spd(emp_cov.as_ref()) {
                let mut blended = Mat::from_fn(d_factors, d_factors, |a, b| {
                    sigma_theta[(a, b)] + gain * (target[(a, b)] - sigma_theta[(a, b)])
                });
                let _ = symmetrize(&mut blended);
                if check_strict_spd_unit_corr(blended.as_ref()) {
                    sigma_theta = blended;
                }
            }
        }

        if step >= avg_start {
            for j in 0..j_cnt {
                for k in 0..items[j].raw.len() {
                    avg_raw[j][k] += items[j].raw[k];
                }
            }
            for a in 0..d_factors {
                for b in 0..d_factors {
                    avg_sigma[(a, b)] += sigma_theta[(a, b)];
                }
            }
            avg_count += 1;
        }
    }

    if avg_count > 0 {
        let inv_avg = 1.0 / (avg_count as f64);
        for j in 0..j_cnt {
            for k in 0..items[j].raw.len() {
                items[j].raw[k] = avg_raw[j][k] * inv_avg;
            }
        }
        if estimate_cov && d_factors >= 2 {
            let mut sig_avg =
                Mat::from_fn(d_factors, d_factors, |a, b| avg_sigma[(a, b)] * inv_avg);
            let _ = symmetrize(&mut sig_avg);
            if check_strict_spd_unit_corr(sig_avg.as_ref()) {
                sigma_theta = sig_avg;
            }
        }
    }

    Ok((items, sigma_theta, true, total_steps))
}

impl MirtModel {
    /// Fit a Multidimensional Item Response Theory model to an $N \times J$ integer-valued
    /// response matrix (`0..K_j-1`, with `NaN` for missing responses).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid responses, all-`NaN` rows, mismatched `item_types` or
    /// `factor_mask`, or invalid hyperparameters.
    pub fn fit(responses: MatRef<'_, f64>, config: &MirtConfig) -> SoResult<MirtFit> {
        let d_factors = config.n_factors;
        if d_factors == 0 {
            return Err(SoError::InvalidInput(
                "MirtConfig::n_factors must be at least 1".to_owned(),
            ));
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "MirtConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("MirtConfig::tol", config.tol)?;

        let (rows, n_cats, patterns) = parse_responses(responses)?;
        let n_obs = rows.len();
        let j_cnt = n_cats.len();

        if d_factors > j_cnt {
            return Err(SoError::InvalidInput(format!(
                "MirtConfig::n_factors ({d_factors}) cannot exceed number of items ({j_cnt})"
            )));
        }

        // Resolve item types.
        let item_types: Vec<ItemType> = if config.item_types.is_empty() {
            n_cats
                .iter()
                .map(|&k| {
                    if k == 2 {
                        ItemType::TwoPl
                    } else {
                        ItemType::Grm
                    }
                })
                .collect()
        } else if config.item_types.len() == 1 {
            vec![config.item_types[0]; j_cnt]
        } else if config.item_types.len() == j_cnt {
            config.item_types.clone()
        } else {
            return Err(SoError::DimensionMismatch {
                context: "MirtConfig::item_types".to_owned(),
                expected: j_cnt,
                actual: config.item_types.len(),
            });
        };

        for (j, (&it, &k)) in item_types.iter().zip(n_cats.iter()).enumerate() {
            if matches!(
                it,
                ItemType::Rasch1Pl | ItemType::TwoPl | ItemType::ThreePl | ItemType::FourPl
            ) && k != 2
            {
                return Err(SoError::InvalidInput(format!(
                    "dichotomous item type {it:?} at item {j} requires 2 categories (0/1), got {k}"
                )));
            }
        }

        // Resolve loading mask (confirmatory vs. exploratory echelon identification).
        let (free_mask, exploratory) = match &config.factor_mask {
            Some(mask) => {
                if mask.len() != j_cnt || mask.iter().any(|r| r.len() != d_factors) {
                    return Err(SoError::DimensionMismatch {
                        context: "MirtConfig::factor_mask".to_owned(),
                        expected: j_cnt,
                        actual: mask.len(),
                    });
                }
                (mask.clone(), false)
            }
            None => {
                let mut m = vec![vec![true; d_factors]; j_cnt];
                if d_factors >= 2 {
                    for (j, row) in m.iter_mut().enumerate() {
                        for slot in row.iter_mut().skip(j + 1) {
                            *slot = false;
                        }
                    }
                }
                (m, true)
            }
        };

        let estimate_cov = config.estimate_factor_cov && !exploratory && d_factors >= 2;
        let has_rasch = item_types.contains(&ItemType::Rasch1Pl);
        let shared_1pl = has_rasch && !config.rasch_fixed_slope;

        let q_per_dim = config.n_quad.unwrap_or(match d_factors {
            1 => 21,
            2 => 15,
            3 => 9,
            _ => 5,
        });
        if q_per_dim < 3 {
            return Err(SoError::InvalidInput(format!(
                "MirtConfig::n_quad must be at least 3, got {q_per_dim}"
            )));
        }

        let mut items =
            initialize_items(&rows, &n_cats, &item_types, &free_mask, exploratory, config);
        let mut sigma_theta = Mat::<f64>::identity(d_factors, d_factors);
        let mut converged = false;
        let mut iterations = 0usize;
        let log_likelihood;

        match config.algorithm {
            MirtAlgorithm::Em => {
                let (nodes_init, _, lw_init) =
                    build_ghq_grid(d_factors, q_per_dim, sigma_theta.as_ref())?;
                let p_init: Vec<MirtItemParams> = items
                    .iter()
                    .map(|it| it.to_item_params(d_factors))
                    .collect();
                let mut prev_ll = eval_marginal_ll(&p_init, &patterns, &nodes_init, &lw_init);

                for iter in 0..config.max_iter {
                    iterations = iter + 1;
                    let (it1, sig1, _) = run_em_step(
                        &items,
                        sigma_theta.as_ref(),
                        &patterns,
                        d_factors,
                        q_per_dim,
                        estimate_cov,
                        shared_1pl,
                        n_obs,
                        config,
                    )?;
                    let (it2, sig2, _) = run_em_step(
                        &it1,
                        sig1.as_ref(),
                        &patterns,
                        d_factors,
                        q_per_dim,
                        estimate_cov,
                        shared_1pl,
                        n_obs,
                        config,
                    )?;

                    let (nodes2, _, lw2) = build_ghq_grid(d_factors, q_per_dim, sig2.as_ref())?;
                    let p2: Vec<MirtItemParams> =
                        it2.iter().map(|it| it.to_item_params(d_factors)).collect();
                    let ll2 = eval_marginal_ll(&p2, &patterns, &nodes2, &lw2);

                    let mut next_items = it2.clone();
                    let mut next_sig = sig2.clone();
                    let mut next_ll = ll2;

                    // Varadhan-Roland SQUAREM with strict SPD + unit-diagonal check on Sigma_theta
                    // and monotone marginal log-likelihood fallback.
                    let x0 =
                        pack_mirt_state(&items, sigma_theta.as_ref(), estimate_cov, shared_1pl);
                    let x1 = pack_mirt_state(&it1, sig1.as_ref(), estimate_cov, shared_1pl);
                    let x2 = pack_mirt_state(&it2, sig2.as_ref(), estimate_cov, shared_1pl);

                    let mut r_sq = 0.0_f64;
                    let mut v_sq = 0.0_f64;
                    let mut r_vec = vec![0.0_f64; x0.len()];
                    let mut v_vec = vec![0.0_f64; x0.len()];
                    for i in 0..x0.len() {
                        let ri = x1[i] - x0[i];
                        let vi = (x2[i] - x1[i]) - ri;
                        r_vec[i] = ri;
                        v_vec[i] = vi;
                        r_sq += ri * ri;
                        v_sq += vi * vi;
                    }
                    if v_sq > 1e-20 && r_sq > 1e-20 {
                        let alpha_sq = -((r_sq / v_sq).sqrt().clamp(1.0, 20.0));
                        let mut x_prop = vec![0.0_f64; x0.len()];
                        for i in 0..x0.len() {
                            x_prop[i] =
                                x0[i] - 2.0 * alpha_sq * r_vec[i] + alpha_sq * alpha_sq * v_vec[i];
                        }
                        if let Some((it_p, sig_p)) =
                            unpack_mirt_state(&x_prop, &items, d_factors, estimate_cov, shared_1pl)
                            && let Ok((it_s, sig_s, _)) = run_em_step(
                                &it_p,
                                sig_p.as_ref(),
                                &patterns,
                                d_factors,
                                q_per_dim,
                                estimate_cov,
                                shared_1pl,
                                n_obs,
                                config,
                            )
                            && let Ok((nodes_s, _, lw_s)) =
                                build_ghq_grid(d_factors, q_per_dim, sig_s.as_ref())
                        {
                            let ps: Vec<MirtItemParams> =
                                it_s.iter().map(|it| it.to_item_params(d_factors)).collect();
                            let lls = eval_marginal_ll(&ps, &patterns, &nodes_s, &lw_s);
                            if lls.is_finite() && lls >= ll2 - 1e-10 {
                                next_items = it_s;
                                next_sig = sig_s;
                                next_ll = lls;
                            }
                        }
                    }

                    let max_dp = items
                        .iter()
                        .zip(next_items.iter())
                        .flat_map(|(a, b)| a.raw.iter().zip(b.raw.iter()))
                        .map(|(&u, &v)| (u - v).abs())
                        .fold(0.0_f64, f64::max);
                    let dl = (next_ll - prev_ll).abs();

                    items = next_items;
                    sigma_theta = next_sig;
                    prev_ll = next_ll;

                    if dl <= config.tol * (1.0 + prev_ll.abs()) && max_dp <= 10.0 * config.tol {
                        converged = true;
                        break;
                    }
                }
                log_likelihood = prev_ll;
            }
            MirtAlgorithm::Mhrm => {
                let (it_m, sig_m, conv_m, iters_m) =
                    fit_mhrm(&rows, items, sigma_theta, d_factors, estimate_cov, config)?;
                items = it_m;
                sigma_theta = sig_m;
                converged = conv_m;
                iterations = iters_m;
                // Evaluate marginal log-likelihood via quadrature when Q = q^D is tractable (<= 4096).
                let q_eval = if d_factors <= 3 { q_per_dim } else { 4 };
                if q_eval.pow(d_factors as u32) <= 4096 {
                    let (nodes, _, lw) = build_ghq_grid(d_factors, q_eval, sigma_theta.as_ref())?;
                    let params_f: Vec<MirtItemParams> = items
                        .iter()
                        .map(|it| it.to_item_params(d_factors))
                        .collect();
                    log_likelihood = eval_marginal_ll(&params_f, &patterns, &nodes, &lw);
                } else {
                    log_likelihood = f64::NAN;
                }
            }
        }

        let item_params: Vec<MirtItemParams> = items
            .iter()
            .map(|it| it.to_item_params(d_factors))
            .collect();
        let mut n_free_params: usize = items.iter().map(|it| it.raw.len()).sum();
        if shared_1pl {
            n_free_params += 1;
        }
        if estimate_cov {
            n_free_params += (d_factors * (d_factors - 1)) / 2;
        }
        let (aic, bic) = if log_likelihood.is_finite() {
            aic_bic(log_likelihood, n_free_params, n_obs)
        } else {
            (f64::NAN, f64::NAN)
        };

        Ok(MirtFit {
            n_factors: d_factors,
            n_items: j_cnt,
            n_obs,
            items: item_params,
            factor_cov: sigma_theta,
            free_slope_mask: free_mask,
            n_free_params,
            log_likelihood,
            aic,
            bic,
            algorithm: config.algorithm,
            n_quad: q_per_dim,
            converged,
            iterations,
        })
    }
}

/// Objective for MAP / MLE person scoring of a single examinee.
struct PersonScoreObj<'a> {
    items: &'a [MirtItemParams],
    row: &'a [i32],
    sig_inv: Option<MatRef<'a, f64>>,
}

impl ScalarObjective for PersonScoreObj<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let mut lp = 0.0_f64;
        let mut buf = Vec::new();
        for (j, &y) in self.row.iter().enumerate() {
            if y >= 0 {
                let k = self.items[j].n_categories;
                if buf.len() < k {
                    buf.resize(k, 0.0);
                }
                eval_item_log_probs(&self.items[j], theta, &mut buf[..k]);
                lp += buf[y as usize];
            }
        }
        if let Some(si) = self.sig_inv {
            let d = theta.len();
            let mut q = 0.0_f64;
            for a in 0..d {
                for b in 0..d {
                    q += theta[a] * si[(a, b)] * theta[b];
                }
            }
            lp -= 0.5 * q;
        }
        Ok(-lp)
    }
}

impl DiffObjective for PersonScoreObj<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let d = theta.len();
        grad.fill(0.0);
        let mut lp = 0.0_f64;
        for (j, &y) in self.row.iter().enumerate() {
            if y >= 0 {
                let (probs, dp) = eval_item_probs_and_dtheta(&self.items[j], theta);
                let yc = y as usize;
                let py = probs[yc].max(1e-15);
                lp += py.ln();
                for k in 0..d {
                    grad[k] -= dp[yc][k] / py;
                }
            }
        }
        if let Some(si) = self.sig_inv {
            let mut q = 0.0_f64;
            for a in 0..d {
                let mut row_s = 0.0_f64;
                for b in 0..d {
                    row_s += si[(a, b)] * theta[b];
                }
                q += theta[a] * row_s;
                grad[a] += row_s;
            }
            lp -= 0.5 * q;
        }
        Ok(-lp)
    }
}

impl MirtFit {
    /// Evaluate category response probabilities $P_j(c \mid \theta)$ for item `item_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on out-of-range `item_idx` or wrong `theta` length.
    pub fn item_probs(&self, item_idx: usize, theta: &[f64]) -> SoResult<Vec<f64>> {
        if item_idx >= self.n_items {
            return Err(SoError::InvalidInput(format!(
                "item_idx {item_idx} out of range for {} items",
                self.n_items
            )));
        }
        if theta.len() != self.n_factors {
            return Err(SoError::DimensionMismatch {
                context: "MirtFit::item_probs theta".to_owned(),
                expected: self.n_factors,
                actual: theta.len(),
            });
        }
        let item = &self.items[item_idx];
        let mut lp = vec![0.0_f64; item.n_categories];
        eval_item_log_probs(item, theta, &mut lp);
        Ok(lp.into_iter().map(f64::exp).collect())
    }

    /// Evaluate the $D \times D$ Fisher information matrix $\mathcal{I}_j(\theta)$ of item `item_idx`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid `item_idx` or `theta` dimension mismatch.
    pub fn item_information(&self, item_idx: usize, theta: &[f64]) -> SoResult<Mat<f64>> {
        if item_idx >= self.n_items {
            return Err(SoError::InvalidInput(format!(
                "item_idx {item_idx} out of range for {} items",
                self.n_items
            )));
        }
        if theta.len() != self.n_factors {
            return Err(SoError::DimensionMismatch {
                context: "MirtFit::item_information theta".to_owned(),
                expected: self.n_factors,
                actual: theta.len(),
            });
        }
        let d = self.n_factors;
        let (probs, dp) = eval_item_probs_and_dtheta(&self.items[item_idx], theta);
        let mut info = Mat::<f64>::zeros(d, d);
        for (c, &pc) in probs.iter().enumerate() {
            if pc > 1e-15 {
                let inv_p = 1.0 / pc;
                for a in 0..d {
                    for b in 0..=a {
                        info[(a, b)] += inv_p * dp[c][a] * dp[c][b];
                    }
                }
            }
        }
        for a in 0..d {
            for b in 0..a {
                info[(b, a)] = info[(a, b)];
            }
        }
        Ok(info)
    }

    /// Evaluate the $D \times D$ total test Fisher information matrix $\mathcal{I}_{\text{test}}(\theta) = \sum_{j=1}^J \mathcal{I}_j(\theta)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `theta` dimension mismatch.
    pub fn test_information(&self, theta: &[f64]) -> SoResult<Mat<f64>> {
        if theta.len() != self.n_factors {
            return Err(SoError::DimensionMismatch {
                context: "MirtFit::test_information theta".to_owned(),
                expected: self.n_factors,
                actual: theta.len(),
            });
        }
        let d = self.n_factors;
        let mut total = Mat::<f64>::zeros(d, d);
        for j in 0..self.n_items {
            let ij = self.item_information(j, theta)?;
            for a in 0..d {
                for b in 0..d {
                    total[(a, b)] += ij[(a, b)];
                }
            }
        }
        Ok(total)
    }

    fn parse_scoring_rows(&self, responses: MatRef<'_, f64>) -> SoResult<Vec<Vec<i32>>> {
        if responses.ncols() != self.n_items {
            return Err(SoError::DimensionMismatch {
                context: "MirtFit scoring responses cols".to_owned(),
                expected: self.n_items,
                actual: responses.ncols(),
            });
        }
        let n = responses.nrows();
        let mut rows = vec![vec![-1_i32; self.n_items]; n];
        for i in 0..n {
            for j in 0..self.n_items {
                let v = responses[(i, j)];
                if !v.is_nan() {
                    if !v.is_finite() || v < 0.0 || (v - v.round()).abs() > 1e-9 {
                        return Err(SoError::InvalidInput(format!(
                            "invalid response {v} at ({i}, {j})"
                        )));
                    }
                    let code = v.round() as i32;
                    if (code as usize) >= self.items[j].n_categories {
                        return Err(SoError::InvalidInput(format!(
                            "response {code} at ({i}, {j}) exceeds item category count {}",
                            self.items[j].n_categories
                        )));
                    }
                    rows[i][j] = code;
                }
            }
        }
        Ok(rows)
    }

    /// Expected A Posteriori (EAP) person latent scores and posterior SDs via Gauss–Hermite quadrature.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on response dimension/range mismatch.
    pub fn score_eap(&self, responses: MatRef<'_, f64>) -> SoResult<PersonScoreResult> {
        let rows = self.parse_scoring_rows(responses)?;
        let n = rows.len();
        let d = self.n_factors;
        let (nodes, _, log_weights) = build_ghq_grid(d, self.n_quad, self.factor_cov.as_ref())?;
        let q_tot = nodes.len();

        let item_log_p: Vec<Vec<f64>> = (0..self.n_items)
            .map(|j| {
                let k_cat = self.items[j].n_categories;
                let mut tbl = vec![0.0_f64; q_tot * k_cat];
                for (g, th) in nodes.iter().enumerate() {
                    eval_item_log_probs(
                        &self.items[j],
                        th,
                        &mut tbl[(g * k_cat)..((g + 1) * k_cat)],
                    );
                }
                tbl
            })
            .collect();

        let per_row: Vec<(Vec<f64>, Vec<f64>)> = rows
            .par_iter()
            .map(|row| {
                let mut lp = vec![0.0_f64; q_tot];
                for g in 0..q_tot {
                    let mut s = log_weights[g];
                    for (j, &y) in row.iter().enumerate() {
                        if y >= 0 {
                            let k = self.items[j].n_categories;
                            s += item_log_p[j][g * k + (y as usize)];
                        }
                    }
                    lp[g] = s;
                }
                let lse = logsumexp(&lp);
                let mut mean = vec![0.0_f64; d];
                let mut second = vec![0.0_f64; d];
                for g in 0..q_tot {
                    let w = (lp[g] - lse).exp();
                    let th = &nodes[g];
                    for k in 0..d {
                        mean[k] += w * th[k];
                        second[k] += w * th[k] * th[k];
                    }
                }
                let sd: Vec<f64> = (0..d)
                    .map(|k| (second[k] - mean[k] * mean[k]).max(0.0).sqrt())
                    .collect();
                (mean, sd)
            })
            .collect();

        let mut scores = Mat::<f64>::zeros(n, d);
        let mut std_errors = Mat::<f64>::zeros(n, d);
        for (i, (m, s)) in per_row.into_iter().enumerate() {
            for k in 0..d {
                scores[(i, k)] = m[k];
                std_errors[(i, k)] = s[k];
            }
        }
        Ok(PersonScoreResult {
            scores,
            std_errors,
            at_boundary: vec![false; n],
        })
    }

    /// Maximum A Posteriori (MAP) person latent scores and posterior Fisher SEs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on response dimension/range mismatch.
    pub fn score_map(&self, responses: MatRef<'_, f64>) -> SoResult<PersonScoreResult> {
        let rows = self.parse_scoring_rows(responses)?;
        let n = rows.len();
        let d = self.n_factors;
        let chol = CholeskySolver::factor(self.factor_cov.as_ref())?;
        let sig_inv = chol.inverse()?;

        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 100,
                grad_tol: 1e-8,
                f_tol: 1e-13,
                x_tol: 1e-11,
            },
            memory: 10,
            ..LbfgsConfig::default()
        };

        let per_row: Vec<(Vec<f64>, Vec<f64>)> = rows
            .par_iter()
            .map(|row| -> SoResult<(Vec<f64>, Vec<f64>)> {
                let obj = PersonScoreObj {
                    items: &self.items,
                    row,
                    sig_inv: Some(sig_inv.as_ref()),
                };
                let x0 = vec![0.0_f64; d];
                let opt = minimize_lbfgs(&obj, &x0, &lbfgs_cfg)?;
                let th = opt.x;
                let mut info = sig_inv.clone();
                for (j, &y) in row.iter().enumerate() {
                    if y >= 0 {
                        let ij = self.item_information(j, &th)?;
                        for a in 0..d {
                            for b in 0..d {
                                info[(a, b)] += ij[(a, b)];
                            }
                        }
                    }
                }
                let inv = invert_symmetric_safe(info.as_ref())?;
                let se = (0..d).map(|k| inv[(k, k)].max(0.0).sqrt()).collect();
                Ok((th, se))
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut scores = Mat::<f64>::zeros(n, d);
        let mut std_errors = Mat::<f64>::zeros(n, d);
        for (i, (m, s)) in per_row.into_iter().enumerate() {
            for k in 0..d {
                scores[(i, k)] = m[k];
                std_errors[(i, k)] = s[k];
            }
        }
        Ok(PersonScoreResult {
            scores,
            std_errors,
            at_boundary: vec![false; n],
        })
    }

    /// Box-constrained Maximum Likelihood (MLE) person latent scores on `[-6, 6]^D`.
    ///
    /// Sets `at_boundary[i] = true` whenever examinee `i` hits the `[-6, 6]^D` box boundary
    /// or exhibits an extreme all-zero / all-maximum response vector, and guards singular
    /// boundary Fisher information cleanly without panicking or failing.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on response dimension/range mismatch.
    pub fn score_mle(&self, responses: MatRef<'_, f64>) -> SoResult<PersonScoreResult> {
        let rows = self.parse_scoring_rows(responses)?;
        let n = rows.len();
        let d = self.n_factors;
        let bounds = Bounds::new(vec![(Some(-6.0), Some(6.0)); d])?;
        let lbfgs_cfg = LbfgsConfig {
            optim: OptimConfig {
                max_iter: 100,
                grad_tol: 1e-8,
                f_tol: 1e-13,
                x_tol: 1e-11,
            },
            memory: 10,
            ..LbfgsConfig::default()
        };

        let per_row: Vec<(Vec<f64>, Vec<f64>, bool)> = rows
            .par_iter()
            .map(|row| -> SoResult<(Vec<f64>, Vec<f64>, bool)> {
                let mut all_min = true;
                let mut all_max = true;
                for (j, &y) in row.iter().enumerate() {
                    if y >= 0 {
                        if y != 0 {
                            all_min = false;
                        }
                        if (y as usize) != self.items[j].n_categories - 1 {
                            all_max = false;
                        }
                    }
                }
                let obj = PersonScoreObj {
                    items: &self.items,
                    row,
                    sig_inv: None,
                };
                let x0 = vec![0.0_f64; d];
                let opt = minimize_lbfgs_b(&obj, &x0, &bounds, &lbfgs_cfg)?;
                let th = opt.x;
                let hit_box = th.iter().any(|&v| v.abs() >= 5.999);
                let boundary = hit_box || all_min || all_max;

                let mut info = Mat::<f64>::zeros(d, d);
                for (j, &y) in row.iter().enumerate() {
                    if y >= 0 {
                        let ij = self.item_information(j, &th)?;
                        for a in 0..d {
                            for b in 0..d {
                                info[(a, b)] += ij[(a, b)];
                            }
                        }
                    }
                }
                let se: Vec<f64> = match invert_symmetric_spd(info.as_ref(), "MLE info") {
                    Ok(inv) => (0..d).map(|k| inv[(k, k)].max(0.0).sqrt()).collect(),
                    Err(_) => {
                        if boundary {
                            vec![f64::INFINITY; d]
                        } else if let Ok(pinv) = invert_symmetric_safe(info.as_ref()) {
                            (0..d).map(|k| pinv[(k, k)].max(0.0).sqrt()).collect()
                        } else {
                            vec![f64::INFINITY; d]
                        }
                    }
                };
                Ok((th, se, boundary))
            })
            .collect::<SoResult<Vec<_>>>()?;

        let mut scores = Mat::<f64>::zeros(n, d);
        let mut std_errors = Mat::<f64>::zeros(n, d);
        let mut at_boundary = Vec::with_capacity(n);
        for (i, (m, s, bnd)) in per_row.into_iter().enumerate() {
            for k in 0..d {
                scores[(i, k)] = m[k];
                std_errors[(i, k)] = s[k];
            }
            at_boundary.push(bnd);
        }
        Ok(PersonScoreResult {
            scores,
            std_errors,
            at_boundary,
        })
    }

    /// Orlando–Thissen (2000) / Kang–Chen (2008) item-fit $S\text{-}\chi^2$ via $O(Q J R_{-j})$
    /// DP rest-score convolution and adjacent cell pooling ($N_{j,b} E_{j,b,c} \ge 1.0$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if responses contain missing (`NaN`) values or invalid shapes.
    pub fn item_fit_s_chi2(&self, responses: MatRef<'_, f64>) -> SoResult<Vec<ItemFitSChi2>> {
        let rows = self.parse_scoring_rows(responses)?;
        if rows.iter().any(|r| r.iter().any(|&v| v < 0)) {
            return Err(SoError::InvalidInput(
                "item_fit_s_chi2 requires complete (non-missing) response data".to_owned(),
            ));
        }
        let d = self.n_factors;
        let (nodes, weights, _) = build_ghq_grid(d, self.n_quad, self.factor_cov.as_ref())?;
        let q_tot = nodes.len();

        // Precompute item probabilities P_j(c | theta_g).
        let item_probs_grid: Vec<Vec<Vec<f64>>> = (0..self.n_items)
            .map(|j| {
                let k = self.items[j].n_categories;
                let mut per_g = Vec::with_capacity(q_tot);
                for th in &nodes {
                    let mut lp = vec![0.0_f64; k];
                    eval_item_log_probs(&self.items[j], th, &mut lp);
                    per_g.push(lp.into_iter().map(f64::exp).collect());
                }
                per_g
            })
            .collect();

        let total_scores: Vec<usize> = rows
            .iter()
            .map(|r| r.iter().map(|&v| v as usize).sum())
            .collect();

        let mut results = Vec::with_capacity(self.n_items);
        for j in 0..self.n_items {
            let k_j = self.items[j].n_categories;
            let max_rest: usize = (0..self.n_items)
                .filter(|&l| l != j)
                .map(|l| self.items[l].n_categories - 1)
                .sum();

            // DP convolution for rest-score distribution f_{-j}(s | theta_g) across all Q nodes.
            let mut f_rest = vec![vec![0.0_f64; max_rest + 1]; q_tot];
            for g in 0..q_tot {
                f_rest[g][0] = 1.0;
                let mut cur_max = 0usize;
                for l in 0..self.n_items {
                    if l == j {
                        continue;
                    }
                    let kl = self.items[l].n_categories;
                    let pl = &item_probs_grid[l][g];
                    let next_max = cur_max + (kl - 1);
                    let mut next = vec![0.0_f64; next_max + 1];
                    for s in 0..=cur_max {
                        let fs = f_rest[g][s];
                        if fs > 0.0 {
                            for c in 0..kl {
                                next[s + c] += fs * pl[c];
                            }
                        }
                    }
                    f_rest[g][..=next_max].copy_from_slice(&next);
                    cur_max = next_max;
                }
            }

            // Observed counts O_{s, c} and expected probabilities E_{s, c} for each rest score s.
            let mut obs_counts = vec![vec![0.0_f64; k_j]; max_rest + 1];
            let mut n_by_s = vec![0.0_f64; max_rest + 1];
            for (i, row) in rows.iter().enumerate() {
                let y = row[j] as usize;
                let rest_s = total_scores[i] - y;
                obs_counts[rest_s][y] += 1.0;
                n_by_s[rest_s] += 1.0;
            }

            let mut exp_probs = vec![vec![0.0_f64; k_j]; max_rest + 1];
            for s in 0..=max_rest {
                let mut denom = 0.0_f64;
                let mut num = vec![0.0_f64; k_j];
                for g in 0..q_tot {
                    let wf = weights[g] * f_rest[g][s];
                    denom += wf;
                    for c in 0..k_j {
                        num[c] += wf * item_probs_grid[j][g][c];
                    }
                }
                if denom > 1e-30 {
                    for c in 0..k_j {
                        exp_probs[s][c] = num[c] / denom;
                    }
                }
            }

            // Pool adjacent rest-score bins until every cell has expected count >= 1.0.
            struct Bin {
                n: f64,
                obs: Vec<f64>,
                exp_cnt: Vec<f64>,
            }
            let mut bins: Vec<Bin> = Vec::new();
            for s in 0..=max_rest {
                if n_by_s[s] <= 0.0 {
                    continue;
                }
                let ec: Vec<f64> = exp_probs[s].iter().map(|&p| n_by_s[s] * p).collect();
                bins.push(Bin {
                    n: n_by_s[s],
                    obs: obs_counts[s].clone(),
                    exp_cnt: ec,
                });
            }

            let mut idx = 0usize;
            while bins.len() > 1 && idx < bins.len() {
                let needs_pool = bins[idx].exp_cnt.iter().any(|&ec| ec < 1.0);
                if needs_pool {
                    if idx + 1 < bins.len() {
                        let next = bins.remove(idx + 1);
                        bins[idx].n += next.n;
                        for c in 0..k_j {
                            bins[idx].obs[c] += next.obs[c];
                            bins[idx].exp_cnt[c] += next.exp_cnt[c];
                        }
                    } else if idx > 0 {
                        let last = bins.pop();
                        if let Some(l) = last {
                            let prev = idx - 1;
                            bins[prev].n += l.n;
                            for c in 0..k_j {
                                bins[prev].obs[c] += l.obs[c];
                                bins[prev].exp_cnt[c] += l.exp_cnt[c];
                            }
                            idx -= 1;
                        }
                    }
                } else {
                    idx += 1;
                }
            }

            let mut stat = 0.0_f64;
            for b in &bins {
                for c in 0..k_j {
                    let e = b.exp_cnt[c];
                    if e > 1e-12 {
                        let diff = b.obs[c] - e;
                        stat += (diff * diff) / e;
                    }
                }
            }

            let n_item_params = match self.items[j].item_type {
                ItemType::Rasch1Pl => 1,
                ItemType::TwoPl => self.free_slope_mask[j].iter().filter(|&&f| f).count() + 1,
                ItemType::ThreePl => self.free_slope_mask[j].iter().filter(|&&f| f).count() + 2,
                ItemType::FourPl => self.free_slope_mask[j].iter().filter(|&&f| f).count() + 3,
                ItemType::Grm | ItemType::Gpcm => {
                    self.free_slope_mask[j].iter().filter(|&&f| f).count() + (k_j - 1)
                }
            };
            let n_bins = bins.len();
            let raw_df = (n_bins * (k_j - 1)).saturating_sub(n_item_params);
            let p_val = if raw_df > 0 {
                ChiSquared::new(raw_df as f64)?.sf(stat).clamp(0.0, 1.0)
            } else {
                f64::NAN
            };

            results.push(ItemFitSChi2 {
                item_index: j,
                s_chi2: stat,
                df: raw_df,
                p_value: p_val,
                n_bins,
            });
        }

        Ok(results)
    }

    /// Maydeu-Olivares & Joe (2006) limited-information $M_2$ global goodness-of-fit test.
    ///
    /// Evaluates the exact multinomial covariance $\Xi_2$ via the Law of Total Covariance on
    /// the Gauss–Hermite grid, constructs the analytical Jacobian $\Delta_2$, extracts the
    /// orthonormal left-nullspace basis $C_2$ via `ordered_q_columns`, and solves
    /// $M_2 = N r_\perp^\top (C_2^\top \Xi_2 C_2)^{-1} r_\perp$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if responses contain missing values, `S <= t` (non-positive df),
    /// or linear algebra fails.
    pub fn m2_fit(&self, responses: MatRef<'_, f64>) -> SoResult<M2FitResult> {
        let rows = self.parse_scoring_rows(responses)?;
        if rows.iter().any(|r| r.iter().any(|&v| v < 0)) {
            return Err(SoError::InvalidInput(
                "m2_fit requires complete (non-missing) response data".to_owned(),
            ));
        }
        let n = rows.len();
        let nf = n as f64;
        let j_cnt = self.n_items;
        let d = self.n_factors;
        let (nodes, weights, _) = build_ghq_grid(d, self.n_quad, self.factor_cov.as_ref())?;
        let q_tot = nodes.len();

        // Build index of first-order (j, c) and second-order (j, c1, l, c2) moments (c >= 1).
        #[derive(Clone, Copy)]
        enum Moment {
            Uni(usize, usize),
            Bi(usize, usize, usize, usize),
        }
        let mut moments = Vec::new();
        for (j, item) in self.items.iter().enumerate() {
            for c in 1..item.n_categories {
                moments.push(Moment::Uni(j, c));
            }
        }
        for j in 0..j_cnt {
            for l in (j + 1)..j_cnt {
                for c1 in 1..self.items[j].n_categories {
                    for c2 in 1..self.items[l].n_categories {
                        moments.push(Moment::Bi(j, c1, l, c2));
                    }
                }
            }
        }
        let s_dim = moments.len();

        // Observed proportions p_hat^(2).
        let mut p_obs = vec![0.0_f64; s_dim];
        for row in &rows {
            for (u, &mom) in moments.iter().enumerate() {
                match mom {
                    Moment::Uni(j, c) => {
                        if row[j] as usize == c {
                            p_obs[u] += 1.0;
                        }
                    }
                    Moment::Bi(j, c1, l, c2) => {
                        if row[j] as usize == c1 && row[l] as usize == c2 {
                            p_obs[u] += 1.0;
                        }
                    }
                }
            }
        }
        for v in &mut p_obs {
            *v /= nf;
        }

        // Helper to evaluate model marginal moments pi^(2)(items) and per-node moment vectors Z_g.
        let eval_moments = |item_slice: &[MirtItemParams]| -> M2MomentsEval {
            let mut p_grid = vec![vec![Vec::new(); j_cnt]; q_tot];
            for (g, th) in nodes.iter().enumerate() {
                for j in 0..j_cnt {
                    let k = item_slice[j].n_categories;
                    let mut lp = vec![0.0_f64; k];
                    eval_item_log_probs(&item_slice[j], th, &mut lp);
                    p_grid[g][j] = lp.into_iter().map(f64::exp).collect();
                }
            }
            let mut z_g = vec![vec![0.0_f64; s_dim]; q_tot];
            let mut pi = vec![0.0_f64; s_dim];
            for g in 0..q_tot {
                let wg = weights[g];
                for (u, &mom) in moments.iter().enumerate() {
                    let val = match mom {
                        Moment::Uni(j, c) => p_grid[g][j][c],
                        Moment::Bi(j, c1, l, c2) => p_grid[g][j][c1] * p_grid[g][l][c2],
                    };
                    z_g[g][u] = val;
                    pi[u] += wg * val;
                }
            }
            (pi, z_g, p_grid)
        };

        let (pi_hat, z_g, p_grid) = eval_moments(&self.items);

        // Exact multinomial covariance Xi_2 via Law of Total Covariance:
        // Xi_2 = sum_g pi_g Cov(e^(2) | theta_g) + sum_g pi_g (Z_g - pi)(Z_g - pi)^T.
        let mut xi2 = Mat::<f64>::zeros(s_dim, s_dim);
        for g in 0..q_tot {
            let wg = weights[g];
            let pg = &p_grid[g];
            let zg = &z_g[g];
            for u in 0..s_dim {
                let mu = moments[u];
                let du = zg[u] - pi_hat[u];
                for v in 0..=u {
                    let mv = moments[v];
                    let dv = zg[v] - pi_hat[v];
                    // Compute E[e_u * e_v | theta_g] respecting I[Y_j=c1]*I[Y_j=c2] = delta_{c1,c2} I[Y_j=c1].
                    let mut items_req: [(usize, usize); 4] = [(usize::MAX, 0); 4];
                    let mut n_req = 0usize;
                    let mut push_req = |it: usize, cat: usize, ok: &mut bool| {
                        for &(req_it, req_cat) in &items_req[..n_req] {
                            if req_it == it {
                                if req_cat != cat {
                                    *ok = false;
                                }
                                return;
                            }
                        }
                        items_req[n_req] = (it, cat);
                        n_req += 1;
                    };
                    let mut compatible = true;
                    match mu {
                        Moment::Uni(j, c) => push_req(j, c, &mut compatible),
                        Moment::Bi(j, c1, l, c2) => {
                            push_req(j, c1, &mut compatible);
                            push_req(l, c2, &mut compatible);
                        }
                    }
                    match mv {
                        Moment::Uni(j, c) => push_req(j, c, &mut compatible),
                        Moment::Bi(j, c1, l, c2) => {
                            push_req(j, c1, &mut compatible);
                            push_req(l, c2, &mut compatible);
                        }
                    }
                    let e_uv = if compatible {
                        let mut prod = 1.0_f64;
                        for &(req_it, req_cat) in &items_req[..n_req] {
                            prod *= pg[req_it][req_cat];
                        }
                        prod
                    } else {
                        0.0
                    };
                    let cov_cond = e_uv - zg[u] * zg[v];
                    xi2[(u, v)] += wg * (cov_cond + du * dv);
                }
            }
        }
        for u in 0..s_dim {
            for v in 0..u {
                xi2[(v, u)] = xi2[(u, v)];
            }
        }
        symmetrize(&mut xi2)?;

        // Jacobian Delta_2 = d pi^(2) / d Psi (exact central differences on free item params).
        let mut jac_cols: Vec<Vec<f64>> = Vec::new();
        let h_eps = 1e-6_f64;
        for j in 0..j_cnt {
            let mut work_items = self.items.clone();
            // Slopes.
            if self.items[j].item_type != ItemType::Rasch1Pl {
                for dim in 0..d {
                    if self.free_slope_mask[j][dim] {
                        let orig = work_items[j].slopes[dim];
                        work_items[j].slopes[dim] = orig + h_eps;
                        let (pp, _, _) = eval_moments(&work_items);
                        work_items[j].slopes[dim] = orig - h_eps;
                        let (pm, _, _) = eval_moments(&work_items);
                        work_items[j].slopes[dim] = orig;
                        jac_cols.push(
                            pp.iter()
                                .zip(pm.iter())
                                .map(|(&a, &b)| (a - b) / (2.0 * h_eps))
                                .collect(),
                        );
                    }
                }
            }
            // Intercepts.
            for k in 0..self.items[j].intercepts.len() {
                let orig = work_items[j].intercepts[k];
                work_items[j].intercepts[k] = orig + h_eps;
                let (pp, _, _) = eval_moments(&work_items);
                work_items[j].intercepts[k] = orig - h_eps;
                let (pm, _, _) = eval_moments(&work_items);
                work_items[j].intercepts[k] = orig;
                jac_cols.push(
                    pp.iter()
                        .zip(pm.iter())
                        .map(|(&a, &b)| (a - b) / (2.0 * h_eps))
                        .collect(),
                );
            }
            // Guessing / upper asymptote.
            if matches!(
                self.items[j].item_type,
                ItemType::ThreePl | ItemType::FourPl
            ) {
                let orig = work_items[j].guessing;
                let h_c = 1e-6_f64.min(0.25 * orig.min(1.0 - orig)).max(1e-8);
                work_items[j].guessing = (orig + h_c).clamp(1e-9, 1.0 - 1e-9);
                let (pp, _, _) = eval_moments(&work_items);
                work_items[j].guessing = (orig - h_c).clamp(1e-9, 1.0 - 1e-9);
                let (pm, _, _) = eval_moments(&work_items);
                work_items[j].guessing = orig;
                jac_cols.push(
                    pp.iter()
                        .zip(pm.iter())
                        .map(|(&a, &b)| (a - b) / (2.0 * h_c))
                        .collect(),
                );
            }
            if self.items[j].item_type == ItemType::FourPl {
                let orig = work_items[j].upper_asymptote;
                let h_u = 1e-6_f64
                    .min(0.25 * (orig - work_items[j].guessing).min(1.0 - orig))
                    .max(1e-8);
                work_items[j].upper_asymptote = (orig + h_u).clamp(1e-9, 1.0 - 1e-9);
                let (pp, _, _) = eval_moments(&work_items);
                work_items[j].upper_asymptote = (orig - h_u).clamp(1e-9, 1.0 - 1e-9);
                let (pm, _, _) = eval_moments(&work_items);
                work_items[j].upper_asymptote = orig;
                jac_cols.push(
                    pp.iter()
                        .zip(pm.iter())
                        .map(|(&a, &b)| (a - b) / (2.0 * h_u))
                        .collect(),
                );
            }
        }

        let t_cols = jac_cols.len();
        let delta2 = Mat::from_fn(s_dim, t_cols, |r, c| jac_cols[c][r]);
        let rank = equilibrated_col_rank(delta2.as_ref())?;
        if rank >= s_dim {
            return Err(SoError::InvalidInput(format!(
                "m2_fit requires positive degrees of freedom (moments S={s_dim}, Jacobian rank={rank})"
            )));
        }

        let df = s_dim - rank;
        let c2 = if rank == t_cols {
            ordered_q_columns(delta2.as_ref(), rank..s_dim, None)?
        } else {
            let svd = so_linalg::SvdSolver::factor_thin(delta2.as_ref())?;
            let u_mat = svd.u();
            let u_rank = Mat::from_fn(s_dim, rank, |r, c| u_mat[(r, c)]);
            ordered_q_columns(u_rank.as_ref(), rank..s_dim, None)?
        };

        let resid: Vec<f64> = p_obs
            .iter()
            .zip(pi_hat.iter())
            .map(|(&p, &m)| p - m)
            .collect();
        let r_perp = mat_vec_mul(c2.as_ref().transpose(), &resid)?;

        let xi_c2 = mat_mul(xi2.as_ref(), c2.as_ref())?;
        let mut c2_xi_c2 = mat_mul(c2.as_ref().transpose(), xi_c2.as_ref())?;
        symmetrize(&mut c2_xi_c2)?;

        let sol = match CholeskySolver::factor(c2_xi_c2.as_ref()) {
            Ok(chol) => {
                let x = chol.solve(so_linalg::col_ref_from_slice(&r_perp))?;
                so_linalg::col_to_vec(x.as_ref())
            }
            Err(_) => {
                let inv = invert_symmetric_safe(c2_xi_c2.as_ref())?;
                mat_vec_mul(inv.as_ref(), &r_perp)?
            }
        };

        let mut quad = 0.0_f64;
        for (&a, &b) in r_perp.iter().zip(sol.iter()) {
            quad += a * b;
        }
        let m2 = (nf * quad).max(0.0);
        let df_f = df as f64;
        let p_value = ChiSquared::new(df_f)?.sf(m2).clamp(0.0, 1.0);
        let rmsea2 = ((m2 - df_f).max(0.0) / (nf * df_f)).sqrt();

        Ok(M2FitResult {
            m2,
            df,
            p_value,
            rmsea2,
        })
    }
}

/// Mantel–Haenszel Differential Item Functioning (DIF) test for dichotomous items (`0`/`1`),
/// stratified by examinee total test score $s = \sum_l Y_{il}$.
///
/// Computes $\hat{\alpha}_{\text{MH}}$, ETS $\Delta_{\text{MH}} = -2.35\ln\hat{\alpha}_{\text{MH}}$,
/// Robins–Breslow–Greenland SE of $\ln\hat{\alpha}_{\text{MH}}$, 1-df $\chi^2_{\text{MH}}$
/// (with optional Yates `0.5` continuity correction), and ETS `A`/`B`/`C` severity flags.
///
/// # Errors
///
/// Returns [`SoError`] on dimension mismatch, non-binary/missing responses, or empty reference/focal group.
pub fn mantel_haenszel_dif(
    responses: MatRef<'_, f64>,
    focal_mask: &[bool],
    yates_correction: bool,
) -> SoResult<Vec<MantelHaenszelDifRow>> {
    let n = responses.nrows();
    let j_cnt = responses.ncols();
    if focal_mask.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "mantel_haenszel_dif focal_mask".to_owned(),
            expected: n,
            actual: focal_mask.len(),
        });
    }
    let n_focal = focal_mask.iter().filter(|&&f| f).count();
    if n_focal == 0 || n_focal == n {
        return Err(SoError::InvalidInput(
            "mantel_haenszel_dif requires non-empty reference and focal groups".to_owned(),
        ));
    }

    let mut bin_cols = vec![vec![0usize; n]; j_cnt];
    let mut tot_score = vec![0usize; n];
    for (i, score_slot) in tot_score.iter_mut().enumerate() {
        let mut s = 0usize;
        for (j, col) in bin_cols.iter_mut().enumerate() {
            let v = responses[(i, j)];
            if !v.is_finite() || (v != 0.0 && v != 1.0) {
                return Err(SoError::InvalidInput(format!(
                    "mantel_haenszel_dif requires binary 0/1 responses, got {v} at ({i}, {j})"
                )));
            }
            let b = usize::from(v == 1.0);
            col[i] = b;
            s += b;
        }
        *score_slot = s;
    }

    let max_s = j_cnt;
    let mut out = Vec::with_capacity(j_cnt);
    for (j, col) in bin_cols.iter().enumerate() {
        // 2x2 table per total score stratum s:
        // Reference (focal == false): A_s (correct), B_s (incorrect)
        // Focal     (focal == true):  C_s (correct), D_s (incorrect)
        let mut a_arr = vec![0.0_f64; max_s + 1];
        let mut b_arr = vec![0.0_f64; max_s + 1];
        let mut c_arr = vec![0.0_f64; max_s + 1];
        let mut d_arr = vec![0.0_f64; max_s + 1];

        for ((&s, &y), &is_foc) in tot_score.iter().zip(col.iter()).zip(focal_mask.iter()) {
            if !is_foc {
                if y == 1 {
                    a_arr[s] += 1.0;
                } else {
                    b_arr[s] += 1.0;
                }
            } else if y == 1 {
                c_arr[s] += 1.0;
            } else {
                d_arr[s] += 1.0;
            }
        }

        let mut r_sum = 0.0_f64;
        let mut s_sum = 0.0_f64;
        let mut num_chi = 0.0_f64;
        let mut var_chi = 0.0_f64;

        // Robins-Breslow-Greenland (1986) exact variance terms for ln(alpha_MH).
        let mut rbg_pr = 0.0_f64;
        let mut rbg_ps_qr = 0.0_f64;
        let mut rbg_qs = 0.0_f64;

        for s in 0..=max_s {
            let a = a_arr[s];
            let b = b_arr[s];
            let c = c_arr[s];
            let d = d_arr[s];
            let n_s = a + b + c + d;
            if n_s <= 1.0 {
                continue;
            }
            let n_ref = a + b;
            let n_foc = c + d;
            let m1 = a + c;
            let m0 = b + d;
            if n_ref == 0.0 || n_foc == 0.0 || m1 == 0.0 || m0 == 0.0 {
                continue;
            }
            let r_s = a * d / n_s;
            let s_s = b * c / n_s;
            let p_s = (a + d) / n_s;
            let q_s = (b + c) / n_s;

            r_sum += r_s;
            s_sum += s_s;
            rbg_pr += p_s * r_s;
            rbg_ps_qr += p_s * s_s + q_s * r_s;
            rbg_qs += q_s * s_s;

            let e_a = (n_ref * m1) / n_s;
            let v_a = (n_ref * n_foc * m1 * m0) / (n_s * n_s * (n_s - 1.0));
            num_chi += a - e_a;
            var_chi += v_a;
        }

        let alpha_mh = if s_sum > 1e-15 && r_sum > 1e-15 {
            r_sum / s_sum
        } else {
            1.0
        };
        let delta_mh = -2.35 * alpha_mh.ln();
        let var_log_alpha = if r_sum > 1e-15 && s_sum > 1e-15 {
            (rbg_pr / (2.0 * r_sum * r_sum)
                + rbg_ps_qr / (2.0 * r_sum * s_sum)
                + rbg_qs / (2.0 * s_sum * s_sum))
                .max(0.0)
        } else {
            0.0
        };
        let log_alpha_se = var_log_alpha.sqrt();

        let corr = if yates_correction { 0.5 } else { 0.0 };
        let chi2 = if var_chi > 1e-15 {
            let adj = (num_chi.abs() - corr).max(0.0);
            (adj * adj) / var_chi
        } else {
            0.0
        };
        let p_value = ChiSquared::new(1.0)?.sf(chi2).clamp(0.0, 1.0);
        let abs_d = delta_mh.abs();
        let ets_flag = if p_value >= 0.05 || abs_d < 1.0 {
            EtsDifFlag::A
        } else if abs_d < 1.5 {
            EtsDifFlag::B
        } else {
            EtsDifFlag::C
        };

        out.push(MantelHaenszelDifRow {
            item_index: j,
            alpha_mh,
            delta_mh,
            log_alpha_se,
            chi2,
            p_value,
            ets_flag,
        });
    }
    Ok(out)
}

/// Two-group GHQ EM fitter for Thissen et al. (1993) likelihood-ratio DIF.
///
/// Reference group has fixed prior $\mathcal{N}(0, I_D)$; focal group prior $(\mu_F, \Sigma_F)$
/// is freely estimated against anchor items. `free_item` optionally frees item `j`'s parameters
/// (`free_slopes`, `free_intercepts`) in the focal group.
#[allow(
    clippy::too_many_arguments,
    reason = "internal two-group EM helper for compact vs augmented LR DIF models"
)]
fn fit_two_group_em(
    ref_pats: &[ResponsePattern],
    foc_pats: &[ResponsePattern],
    n_foc: usize,
    init_items: &[UnconstrainedItem],
    d_factors: usize,
    q_per_dim: usize,
    config: &MirtConfig,
    free_item: Option<(usize, bool, bool)>,
) -> SoResult<f64> {
    let j_cnt = init_items.len();
    let mut ref_items = init_items.to_vec();
    let mut foc_items = init_items.to_vec();

    let (base_nodes, _, log_weights) = build_ghq_grid(
        d_factors,
        q_per_dim,
        Mat::<f64>::identity(d_factors, d_factors).as_ref(),
    )?;
    let q_tot = base_nodes.len();

    let mut mu_f = vec![0.0_f64; d_factors];
    let mut sd_f = vec![1.0_f64; d_factors];
    let mut prev_ll = f64::NEG_INFINITY;

    let lbfgs_cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter: 20,
            grad_tol: 1e-6,
            f_tol: 1e-12,
            x_tol: 1e-10,
        },
        memory: 8,
        ..LbfgsConfig::default()
    };

    let max_em = config.max_iter.min(120);
    for iter in 0..max_em {
        let foc_nodes: Vec<Vec<f64>> = base_nodes
            .iter()
            .map(|xi| (0..d_factors).map(|k| mu_f[k] + sd_f[k] * xi[k]).collect())
            .collect();

        let ref_params: Vec<MirtItemParams> = ref_items
            .iter()
            .map(|it| it.to_item_params(d_factors))
            .collect();
        let foc_params: Vec<MirtItemParams> = foc_items
            .iter()
            .map(|it| it.to_item_params(d_factors))
            .collect();

        let (ll_r, rb_r, _) =
            e_step_tables(&ref_params, ref_pats, &base_nodes, &log_weights, d_factors);
        let (ll_f, rb_f, _) =
            e_step_tables(&foc_params, foc_pats, &foc_nodes, &log_weights, d_factors);
        let cur_ll = ll_r + ll_f;

        if iter > 2 && (cur_ll - prev_ll).abs() <= config.tol.max(1e-6) * (1.0 + cur_ll.abs()) {
            return Ok(cur_ll);
        }
        prev_ll = cur_ll;

        // Update focal latent mean & diagonal SD from focal posterior weights.
        let mut sum_mu = vec![0.0_f64; d_factors];
        let mut sum_sq = vec![0.0_f64; d_factors];
        // Use item 0's posterior weight totals at each node (equal to total focal posterior mass at g).
        let k0 = foc_items[0].n_cat;
        let rb0 = &rb_f[0];
        let mut tot_mass = 0.0_f64;
        for (g, th) in foc_nodes.iter().enumerate() {
            let mut wg = 0.0_f64;
            for c in 0..k0 {
                wg += rb0[g * k0 + c];
            }
            tot_mass += wg;
            for k in 0..d_factors {
                sum_mu[k] += wg * th[k];
                sum_sq[k] += wg * th[k] * th[k];
            }
        }
        let denom = tot_mass.max(n_foc as f64).max(1.0);
        for k in 0..d_factors {
            let m = (sum_mu[k] / denom).clamp(-3.0, 3.0);
            let v = (sum_sq[k] / denom - m * m).clamp(0.15, 4.0);
            mu_f[k] = m;
            sd_f[k] = v.sqrt();
        }

        // M-step per item: anchored items pool (base_nodes, rb_r) + (foc_nodes, rb_f);
        // freed target item optimizes ref & foc (or uniform shift) separately.
        let mut comb_nodes = Vec::with_capacity(2 * q_tot);
        comb_nodes.extend_from_slice(&base_nodes);
        comb_nodes.extend_from_slice(&foc_nodes);

        for j in 0..j_cnt {
            match free_item {
                Some((target_j, free_slopes, free_ints)) if target_j == j => {
                    if free_slopes && free_ints {
                        let obj_r = ItemMStepObj {
                            template: &ref_items[j],
                            d_factors,
                            nodes: &base_nodes,
                            r_bar: &rb_r[j],
                            guessing_prior: config.guessing_prior,
                        };
                        ref_items[j].raw = minimize_lbfgs(&obj_r, &ref_items[j].raw, &lbfgs_cfg)?.x;

                        let obj_f = ItemMStepObj {
                            template: &foc_items[j],
                            d_factors,
                            nodes: &foc_nodes,
                            r_bar: &rb_f[j],
                            guessing_prior: config.guessing_prior,
                        };
                        foc_items[j].raw = minimize_lbfgs(&obj_f, &foc_items[j].raw, &lbfgs_cfg)?.x;
                    } else if free_ints {
                        // Uniform DIF: shared slope(s), separate intercept(s).
                        let n_sl = if ref_items[j].item_type == ItemType::Rasch1Pl {
                            0
                        } else {
                            ref_items[j].free_dims.len()
                        };
                        let n_int = ref_items[j].raw.len() - n_sl;
                        let mut comb_rb = Vec::with_capacity(rb_r[j].len() + rb_f[j].len());
                        comb_rb.extend_from_slice(&rb_r[j]);
                        comb_rb.extend_from_slice(&rb_f[j]);
                        // First update pooled params, then refine group-specific intercepts holding slopes fixed.
                        let obj_pool = ItemMStepObj {
                            template: &ref_items[j],
                            d_factors,
                            nodes: &comb_nodes,
                            r_bar: &comb_rb,
                            guessing_prior: config.guessing_prior,
                        };
                        let pooled = minimize_lbfgs(&obj_pool, &ref_items[j].raw, &lbfgs_cfg)?.x;
                        ref_items[j].raw[..n_sl].copy_from_slice(&pooled[..n_sl]);
                        foc_items[j].raw[..n_sl].copy_from_slice(&pooled[..n_sl]);
                        // Optimize ref intercepts holding slopes fixed, then foc intercepts.
                        if n_int > 0 {
                            let obj_r = ItemMStepObj {
                                template: &ref_items[j],
                                d_factors,
                                nodes: &base_nodes,
                                r_bar: &rb_r[j],
                                guessing_prior: config.guessing_prior,
                            };
                            let mut r_fixed = ref_items[j].raw.clone();
                            let opt_r = minimize_lbfgs(&obj_r, &r_fixed, &lbfgs_cfg)?.x;
                            r_fixed[n_sl..].copy_from_slice(&opt_r[n_sl..]);
                            ref_items[j].raw = r_fixed;

                            let obj_f = ItemMStepObj {
                                template: &foc_items[j],
                                d_factors,
                                nodes: &foc_nodes,
                                r_bar: &rb_f[j],
                                guessing_prior: config.guessing_prior,
                            };
                            let mut f_fixed = foc_items[j].raw.clone();
                            let opt_f = minimize_lbfgs(&obj_f, &f_fixed, &lbfgs_cfg)?.x;
                            f_fixed[n_sl..].copy_from_slice(&opt_f[n_sl..]);
                            foc_items[j].raw = f_fixed;
                        }
                    }
                }
                _ => {
                    let mut comb_rb = Vec::with_capacity(rb_r[j].len() + rb_f[j].len());
                    comb_rb.extend_from_slice(&rb_r[j]);
                    comb_rb.extend_from_slice(&rb_f[j]);
                    let obj = ItemMStepObj {
                        template: &ref_items[j],
                        d_factors,
                        nodes: &comb_nodes,
                        r_bar: &comb_rb,
                        guessing_prior: config.guessing_prior,
                    };
                    let sol = minimize_lbfgs(&obj, &ref_items[j].raw, &lbfgs_cfg)?.x;
                    ref_items[j].raw = sol.clone();
                    foc_items[j].raw = sol;
                }
            }
        }
    }

    Ok(prev_ll)
}

/// Apply Benjamini–Hochberg FDR adjustment to a slice of p-values.
fn bh_fdr_adjust(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    if m == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]));
    let mut adj = vec![1.0_f64; m];
    let mf = m as f64;
    let mut running_min = 1.0_f64;
    for (rank_rev, &idx) in order.iter().enumerate().rev() {
        let rank = (rank_rev + 1) as f64;
        let v = (p_values[idx] * mf / rank).min(running_min).clamp(0.0, 1.0);
        running_min = v;
        adj[idx] = v;
    }
    adj
}

/// Thissen et al. (1993) two-group likelihood-ratio Differential Item Functioning (DIF) test.
///
/// Fits a two-group GHQ EM model with Reference prior $\mathcal{N}(0, I_D)$ and freely estimated
/// Focal prior $\mathcal{N}(\mu_F, \Sigma_F)$ anchored on all other items, comparing the
/// constrained compact model $\mathcal{M}_0$ against per-item augmented models $\mathcal{M}_{1,j}$
/// according to `dif_type` (`Uniform`, `Omnibus`, or `NonUniform`), returning $G^2_j$,
/// $\Delta \text{df}_j$, unadjusted p-values, and BH-FDR adjusted p-values.
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs, empty reference/focal groups, or invalid config.
pub fn lr_dif(
    responses: MatRef<'_, f64>,
    focal_mask: &[bool],
    config: &MirtConfig,
    dif_type: DifType,
) -> SoResult<Vec<LrDifRow>> {
    let (rows, n_cats, _) = parse_responses(responses)?;
    let n = rows.len();
    let j_cnt = n_cats.len();
    if focal_mask.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "lr_dif focal_mask".to_owned(),
            expected: n,
            actual: focal_mask.len(),
        });
    }
    let d_factors = config.n_factors;
    if d_factors == 0 {
        return Err(SoError::InvalidInput(
            "lr_dif requires n_factors >= 1".to_owned(),
        ));
    }

    let mut ref_map: BTreeMap<Vec<i32>, usize> = BTreeMap::new();
    let mut foc_map: BTreeMap<Vec<i32>, usize> = BTreeMap::new();
    let mut n_ref = 0usize;
    let mut n_foc = 0usize;
    for (row, &is_foc) in rows.iter().zip(focal_mask.iter()) {
        if is_foc {
            *foc_map.entry(row.clone()).or_insert(0) += 1;
            n_foc += 1;
        } else {
            *ref_map.entry(row.clone()).or_insert(0) += 1;
            n_ref += 1;
        }
    }
    if n_ref < 2 || n_foc < 2 {
        return Err(SoError::InsufficientObservations {
            context: "lr_dif reference/focal groups".to_owned(),
            required: 2,
            actual: n_ref.min(n_foc),
        });
    }
    let ref_pats: Vec<ResponsePattern> = ref_map
        .into_iter()
        .map(|(resp, cnt)| ResponsePattern {
            resp,
            count: cnt as f64,
        })
        .collect();
    let foc_pats: Vec<ResponsePattern> = foc_map
        .into_iter()
        .map(|(resp, cnt)| ResponsePattern {
            resp,
            count: cnt as f64,
        })
        .collect();

    let item_types: Vec<ItemType> = if config.item_types.is_empty() {
        n_cats
            .iter()
            .map(|&k| {
                if k == 2 {
                    ItemType::TwoPl
                } else {
                    ItemType::Grm
                }
            })
            .collect()
    } else if config.item_types.len() == 1 {
        vec![config.item_types[0]; j_cnt]
    } else if config.item_types.len() == j_cnt {
        config.item_types.clone()
    } else {
        return Err(SoError::DimensionMismatch {
            context: "lr_dif item_types".to_owned(),
            expected: j_cnt,
            actual: config.item_types.len(),
        });
    };

    let (free_mask, exploratory) = match &config.factor_mask {
        Some(mask) => (mask.clone(), false),
        None => {
            let mut m = vec![vec![true; d_factors]; j_cnt];
            if d_factors >= 2 {
                for (j, row) in m.iter_mut().enumerate() {
                    for slot in row.iter_mut().skip(j + 1) {
                        *slot = false;
                    }
                }
            }
            (m, true)
        }
    };

    let q_per_dim = config.n_quad.unwrap_or(match d_factors {
        1 => 15,
        2 => 11,
        _ => 7,
    });
    let init_items = initialize_items(&rows, &n_cats, &item_types, &free_mask, exploratory, config);

    // Compact model M_0: all item parameters equal across Reference and Focal groups.
    let ll_0 = fit_two_group_em(
        &ref_pats,
        &foc_pats,
        n_foc,
        &init_items,
        d_factors,
        q_per_dim,
        config,
        None,
    )?;

    let per_item: Vec<(f64, usize, f64)> = (0..j_cnt)
        .into_par_iter()
        .map(|j| -> SoResult<(f64, usize, f64)> {
            let n_sl = if init_items[j].item_type == ItemType::Rasch1Pl {
                0
            } else {
                init_items[j].free_dims.len()
            };
            let n_int = init_items[j].raw.len() - n_sl;
            let (g2, df) = match dif_type {
                DifType::Uniform => {
                    let ll_u = fit_two_group_em(
                        &ref_pats,
                        &foc_pats,
                        n_foc,
                        &init_items,
                        d_factors,
                        q_per_dim,
                        config,
                        Some((j, false, true)),
                    )?;
                    ((2.0 * (ll_u - ll_0)).max(0.0), n_int.max(1))
                }
                DifType::Omnibus => {
                    let ll_a = fit_two_group_em(
                        &ref_pats,
                        &foc_pats,
                        n_foc,
                        &init_items,
                        d_factors,
                        q_per_dim,
                        config,
                        Some((j, true, true)),
                    )?;
                    ((2.0 * (ll_a - ll_0)).max(0.0), (n_sl + n_int).max(1))
                }
                DifType::NonUniform => {
                    let ll_u = fit_two_group_em(
                        &ref_pats,
                        &foc_pats,
                        n_foc,
                        &init_items,
                        d_factors,
                        q_per_dim,
                        config,
                        Some((j, false, true)),
                    )?;
                    let ll_a = fit_two_group_em(
                        &ref_pats,
                        &foc_pats,
                        n_foc,
                        &init_items,
                        d_factors,
                        q_per_dim,
                        config,
                        Some((j, true, true)),
                    )?;
                    ((2.0 * (ll_a - ll_u)).max(0.0), n_sl.max(1))
                }
            };
            let pv = ChiSquared::new(df as f64)?.sf(g2).clamp(0.0, 1.0);
            Ok((g2, df, pv))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let raw_p: Vec<f64> = per_item.iter().map(|&(_, _, p)| p).collect();
    let adj_p = bh_fdr_adjust(&raw_p);

    let out = per_item
        .into_iter()
        .zip(adj_p)
        .enumerate()
        .map(|(j, ((g2, df, p_value), p_value_adj))| LrDifRow {
            item_index: j,
            g2,
            df,
            p_value,
            p_value_adj,
        })
        .collect();
    Ok(out)
}
