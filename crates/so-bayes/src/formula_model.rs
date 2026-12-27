//! `brms`/`Bambi`-style formula probabilistic programming frontend ([`BayesFormulaModel`])
//! backed by single-truth [`so_formula::Formula`] lowering and [`CompiledBayesModel`].
//!
//! [`BayesFormulaModel`] lowers Wilkinson–Rogers formulas with optional `lme4`-style
//! mixed-effects blocks (`(1 | group)`, `(1 + x | group)`, `(1 + x || group)`) and
//! `offset(...)` terms directly into an immutable, `Sync` [`CompiledBayesModel`] ready
//! for [`sample_nuts`], [`sample_walnuts`], [`sample_mclmc`], [`fit_laplace`],
//! [`fit_advi`], [`fit_pathfinder`], and sparse marginal Laplace inference.
//!
//! # Key Guarantees
//!
//! - **Strict ADR-005 / ADR-008 (`N6`) data hygiene:** Rejects [`MissingPolicy::Propagate`]
//!   with [`SoError::InvalidInput`], rejects `±Inf` in response, predictors, groups,
//!   offsets, and Binomial trials even under [`MissingPolicy::Omit`] with
//!   [`SoError::NonFiniteInput`], validates lossless `i64` range `|v| <= 2^53` across
//!   `lhs`, `main`, numeric `random_effects`, `offsets`, and Binomial trials, and enforces
//!   family outcome domains.
//! - **Internally centered fixed effects:** Mean-centers non-intercept predictors when an
//!   intercept is present, restoring the original-scale `"(Intercept)"` deterministically
//!   as $\alpha = \alpha_c - \bar{x}^\top \beta$.
//! - **Auto-scaled weakly informative priors (`brms`/`Bambi` parity):** Automatically
//!   scales fixed-effect slopes ($2.5 s_{\text{scale}} / s_{x_j}$), centered intercept
//!   ($t_3$ location-scale), residual/group standard deviations (`Exponential(1 / s)` by
//!   default, or configurable `HalfNormal` / `HalfCauchy`), Student-$t$ degrees of freedom
//!   ($\operatorname{Gamma}(2, 0.1)$), and Negative-Binomial concentration
//!   ($\operatorname{Gamma}(2, 0.5)$).
//! - **Dual-parameterization random effects (`I2`):** Supports both
//!   [`RandomEffectsParam::NonCentered`] (default; nonsingular at $\tau \to 0$) and
//!   [`RandomEffectsParam::Centered`] with exact marginal-likelihood equivalence, plus
//!   unconstrained `theta_indices` / `u_indices` partition metadata.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_autodiff::{Var, lower_tri_index};
use so_core::{
    ColumnView, MissingPolicy, SoError, SoResult, SoRng, TableView, validate_finite_slice,
    validate_positive,
};
use so_dist::{
    Bernoulli, Binomial, ContinuousDist, DiscreteDist, NegativeBinomial, Normal, Poisson, StudentT,
};
use so_formula::{ArithExpr, Factor, Formula, FormulaEncoding, RandomEffectSpec};
use so_linalg::{Mat, accurate_mean};
use so_special::{expit, lgamma, ln_binomial, softplus};

use crate::mcmc::{
    InferenceData, MclmcConfig, NutsConfig, WalnutsConfig, sample_mclmc, sample_nuts,
    sample_walnuts,
};
use crate::model::{CompiledBayesModel, ModelBuilder};
use crate::vi::{
    AdviConfig, AdviResult, LaplaceConfig, LaplaceResult, PathfinderConfig, PathfinderResult,
    fit_advi, fit_laplace, fit_pathfinder,
};

const MAX_EXACT_F64_INT: u64 = 1_u64 << 53;
const MAX_EXACT_F64_INT_F64: f64 = (1_u64 << 53) as f64;

// =============================================================================
// Public Configuration & Metadata Types
// =============================================================================

/// Supported likelihood families for [`BayesFormulaModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BayesFamily {
    /// Normal linear model $y_i \sim \mathcal{N}(\eta_i, \sigma^2)$ (identity link).
    Gaussian,
    /// Robust Student-$t$ model $y_i \sim t_\nu(\eta_i, \sigma)$ (identity link).
    StudentT,
    /// Binary logistic model $y_i \sim \operatorname{Bernoulli}(\operatorname{expit}(\eta_i))$ (logit link).
    Bernoulli,
    /// Binomial logistic model $y_i \sim \operatorname{Binomial}(n_i, \operatorname{expit}(\eta_i))$ (logit link).
    Binomial,
    /// Poisson count model $y_i \sim \operatorname{Poisson}(e^{\eta_i})$ (log link).
    Poisson,
    /// Overdispersed NB2 count model $y_i \sim \operatorname{NegBin2}(e^{\eta_i}, \phi)$ (log link).
    NegativeBinomial,
}

/// Random-effects parameterization strategy for `(1 | group)` / `(1 + x | group)` terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RandomEffectsParam {
    /// Non-centered parameterization $u = \operatorname{diag}(\tau) L_\Omega z$,
    /// $z \sim \mathcal{N}(0, I)$ (default; eliminates funnel geometry and stays nonsingular as $\tau \to 0$).
    #[default]
    NonCentered,
    /// Centered parameterization $u \sim \mathcal{N}(0, \operatorname{diag}(\tau) L_\Omega L_\Omega^\top \operatorname{diag}(\tau))$.
    Centered,
}

/// Weakly informative scale prior family for residual $\sigma$ and group SDs $\tau$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoScalePrior {
    /// $\operatorname{Exponential}(1 / s)$ (`rstanarm`-style auto-scaled default).
    #[default]
    Exponential,
    /// $\operatorname{HalfNormal}(s)$.
    HalfNormal,
    /// $\operatorname{HalfCauchy}(s)$.
    HalfCauchy,
}

/// Configuration for building a [`BayesFormulaModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BayesFormulaConfig {
    /// Missing-value policy (`Raise` or `Omit`; `Propagate` is refused per ADR-008 `N6`).
    pub missing: MissingPolicy,
    /// Random-effects parameterization (`NonCentered` default, or `Centered`).
    pub random_effects_param: RandomEffectsParam,
    /// Internally mean-center non-intercept fixed-effect predictors when an intercept is present (default `true`).
    pub center_predictors: bool,
    /// Weakly informative scale prior family for $\sigma$ and group SDs $\tau$ (default `Exponential`).
    pub scale_prior: AutoScalePrior,
    /// Multiplier for auto-scaled slope and intercept priors (default `2.5`).
    pub prior_scale_multiplier: f64,
    /// LKJ Cholesky shape parameter $\eta > 0$ for correlated random effects $q_b \ge 2$ (default `2.0`).
    pub lkj_eta: f64,
    /// Table column name supplying Binomial trial counts $n_i$ (for [`BayesFamily::Binomial`]).
    pub binomial_trials_col: Option<String>,
    /// External slice supplying Binomial trial counts $n_i$ aligned to raw table rows (for [`BayesFamily::Binomial`]).
    pub binomial_trials: Option<Vec<f64>>,
}

impl Default for BayesFormulaConfig {
    fn default() -> Self {
        Self {
            missing: MissingPolicy::Raise,
            random_effects_param: RandomEffectsParam::NonCentered,
            center_predictors: true,
            scale_prior: AutoScalePrior::Exponential,
            prior_scale_multiplier: 2.5,
            lkj_eta: 2.0,
            binomial_trials_col: None,
            binomial_trials: None,
        }
    }
}

/// Metadata for one materialized random-effects block in [`BayesFormulaModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomEffectBlockMeta {
    /// Grouping factor name (e.g., `"group"` or `"g1:g2"`).
    pub group_name: String,
    /// Ordered observed group level labels (`0..n_groups`).
    pub group_levels: Vec<String>,
    /// Random-effect term column names (`["(Intercept)"]` or `["(Intercept)", "x"]`).
    pub col_names: Vec<String>,
    /// Whether this block uses correlated random effects (`|` vs `||`).
    pub correlated: bool,
    /// Unconstrained indices of the latent variables belonging to this block (subset of `u_indices`).
    pub u_indices: Vec<usize>,
    /// Unconstrained indices of the SD/correlation hyperparameters for this block (subset of `theta_indices`).
    pub hyper_indices: Vec<usize>,
}

/// Internal runtime structure enabling exact pointwise log-likelihood evaluation
/// for families built via `add_potential` (`Binomial`, `NegativeBinomial`).
#[derive(Debug, Clone)]
struct ReEvalBlock {
    group_codes: Vec<usize>,
    /// Row-major `n_obs x q_b` design matrix values.
    design_row_major: Vec<f64>,
    q: usize,
    /// `[group][term]` constrained output indices of $u_{b, g, r}$.
    effect_c_indices: Vec<Vec<usize>>,
}

/// Compiled `brms`/`Bambi`-style Bayesian formula model.
///
/// Wraps a [`CompiledBayesModel`] together with formula encoding metadata, centered
/// predictor statistics, unconstrained `theta_indices` / `u_indices` partitioning for
/// hierarchical random effects, and convenience inference entrypoints.
#[derive(Debug, Clone)]
pub struct BayesFormulaModel {
    compiled: CompiledBayesModel,
    family: BayesFamily,
    random_effects_param: RandomEffectsParam,
    encoding: FormulaEncoding,
    kept_rows: Vec<usize>,
    response: Vec<f64>,
    binomial_trials: Option<Vec<u64>>,
    has_intercept: bool,
    centered_predictors: bool,
    fixed_effect_names: Vec<String>,
    predictor_means: Vec<f64>,
    predictor_sds: Vec<f64>,
    theta_indices: Vec<usize>,
    u_indices: Vec<usize>,
    random_effect_blocks: Vec<RandomEffectBlockMeta>,
    // Lightweight metadata for exact pointwise log-likelihood & posterior predictive sampling.
    intercept_c_index: Option<usize>,
    slope_c_indices: Vec<usize>,
    aux_c_index: Option<usize>,
    nu_c_index: Option<usize>,
    x_centered_row_major: Vec<f64>,
    n_slopes: usize,
    offset: Option<Vec<f64>>,
    re_eval_blocks: Vec<ReEvalBlock>,
}

impl BayesFormulaModel {
    /// Parse `formula` and build a [`BayesFormulaModel`] from `table`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on formula syntax errors, missing/non-finite/out-of-domain data,
    /// [`MissingPolicy::Propagate`], lossy `i64 > 2^53`, or invalid configuration.
    pub fn from_formula(
        formula: &str,
        table: &TableView<'_>,
        family: BayesFamily,
        config: &BayesFormulaConfig,
    ) -> SoResult<Self> {
        let parsed = Formula::parse(formula)?;
        Self::from_parsed(&parsed, table, family, config)
    }

    /// Build a [`BayesFormulaModel`] from a pre-parsed [`Formula`] and [`TableView`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on missing/non-finite/out-of-domain data,
    /// [`MissingPolicy::Propagate`], lossy `i64 > 2^53`, unsupported FE/IV blocks, or
    /// invalid configuration.
    pub fn from_parsed(
        formula: &Formula,
        table: &TableView<'_>,
        family: BayesFamily,
        config: &BayesFormulaConfig,
    ) -> SoResult<Self> {
        validate_config(family, config)?;
        if formula.lhs.is_none() {
            return Err(SoError::InvalidInput(
                "BayesFormulaModel requires a two-sided formula with a response variable"
                    .to_owned(),
            ));
        }
        if !formula.fe_terms.is_empty() {
            return Err(SoError::UnsupportedOperation(
                "BayesFormulaModel does not support absorbed `| fe` blocks; use `(1 | group)` random effects instead"
                    .to_owned(),
            ));
        }
        if formula.iv.is_some() {
            return Err(SoError::UnsupportedOperation(
                "BayesFormulaModel does not support instrumental-variables `| (endog ~ z)` blocks"
                    .to_owned(),
            ));
        }

        // Lossless i64 validation across lhs, main, numeric random effects, offsets, and trials.
        formula.validate_lossless_numeric_i64("BayesFormulaModel", table)?;
        validate_extra_lossless_i64(formula, table, config.binomial_trials_col.as_deref())?;

        // Prepare auxiliary Binomial trials for atomic listwise alignment & ±Inf rejection.
        let mut aux_numeric: Vec<(&str, &[f64])> = Vec::new();
        let mut aux_table_cols: Vec<&str> = Vec::new();
        if family == BayesFamily::Binomial {
            if let Some(ref trials) = config.binomial_trials {
                aux_numeric.push(("binomial_trials", trials.as_slice()));
            } else if let Some(ref col) = config.binomial_trials_col {
                aux_table_cols.push(col.as_str());
            }
        }

        let dm =
            formula.materialize_with_aux(table, config.missing, &aux_numeric, &aux_table_cols)?;

        let n_obs = dm.nrows();
        let y_col = dm.y.as_ref().ok_or_else(|| {
            SoError::InvalidInput("BayesFormulaModel expected materialized response `y`".to_owned())
        })?;
        let y: Vec<f64> = (0..n_obs).map(|i| y_col[i]).collect();
        validate_finite_slice("y", &y)?;

        // Extract and validate Binomial trials aligned to `dm.kept_rows` if needed.
        let binomial_trials = if family == BayesFamily::Binomial {
            let raw_trials = extract_binomial_trials_aligned(table, config, &dm.kept_rows)?;
            Some(validate_binomial_outcomes(&y, &raw_trials)?)
        } else {
            validate_family_outcomes(family, &y)?;
            None
        };

        if let Some(ref off) = dm.offset {
            validate_finite_slice("offset", off)?;
        }

        let has_intercept = dm.encoding.main.has_intercept;
        let n_cols = dm.ncols();
        if n_cols == 0 && dm.random_effects.is_empty() {
            return Err(SoError::InvalidInput(
                "BayesFormulaModel requires at least one fixed-effect or random-effect term"
                    .to_owned(),
            ));
        }

        let slope_offset = usize::from(has_intercept);
        let n_slopes = n_cols.saturating_sub(slope_offset);
        let center_predictors = config.center_predictors && has_intercept && n_slopes > 0;

        // Compute predictor means/SDs and centered slope design matrix.
        let mut predictor_means = Vec::with_capacity(n_slopes);
        let mut predictor_sds = Vec::with_capacity(n_slopes);
        let mut x_centered = Mat::<f64>::zeros(n_obs, n_slopes);
        let mut x_centered_row_major = vec![0.0_f64; n_obs * n_slopes];

        for j in 0..n_slopes {
            let col_idx = j + slope_offset;
            let col_vals: Vec<f64> = (0..n_obs).map(|i| dm.x[(i, col_idx)]).collect();
            validate_finite_slice(&dm.col_names[col_idx], &col_vals)?;
            let mean = accurate_mean(&col_vals)?;
            let sd = sample_sd(&col_vals, mean);
            predictor_means.push(mean);
            predictor_sds.push(sd);
            let shift = if center_predictors { mean } else { 0.0 };
            for i in 0..n_obs {
                let v = col_vals[i] - shift;
                x_centered[(i, j)] = v;
                x_centered_row_major[i * n_slopes + j] = v;
            }
        }

        // Compute response statistics for brms/Bambi auto-scaled weakly informative priors.
        let y_mean = accurate_mean(&y)?;
        let y_sd_raw = sample_sd(&y, y_mean);
        let y_sd = if y_sd_raw > 0.0 { y_sd_raw } else { 1.0 };
        let y_median = median_slice(&y);
        let mult = config.prior_scale_multiplier;

        let intercept_loc = match family {
            BayesFamily::Gaussian | BayesFamily::StudentT => y_median,
            BayesFamily::Bernoulli | BayesFamily::Binomial => 0.0,
            BayesFamily::Poisson | BayesFamily::NegativeBinomial => y_mean.max(0.5).ln(),
        };
        let intercept_scale = match family {
            BayesFamily::Gaussian | BayesFamily::StudentT => {
                let raw = mult * y_sd;
                if raw.is_finite() {
                    raw.clamp(1.0, 1e12)
                } else {
                    1e12
                }
            }
            BayesFamily::Bernoulli
            | BayesFamily::Binomial
            | BayesFamily::Poisson
            | BayesFamily::NegativeBinomial => mult.clamp(1e-12, 1e12),
        };
        let sigma_auto_scale = match family {
            BayesFamily::Gaussian | BayesFamily::StudentT => y_sd,
            BayesFamily::Bernoulli
            | BayesFamily::Binomial
            | BayesFamily::Poisson
            | BayesFamily::NegativeBinomial => 1.0,
        };

        let mut mb = ModelBuilder::new();
        let mut seen_param_names: BTreeSet<String> = BTreeSet::new();
        let mut theta_indices: Vec<usize> = Vec::new();
        let mut u_indices: Vec<usize> = Vec::new();
        let mut fixed_effect_names: Vec<String> = Vec::new();

        // 1. Fixed-effect intercept (in theta).
        let (intercept_var, intercept_c_index) = if has_intercept {
            let rv_name = if center_predictors {
                "Intercept_centered"
            } else {
                "(Intercept)"
            };
            register_unique_param_name(&mut seen_param_names, rv_name)?;
            let h = mb.student_t(rv_name, 3.0, intercept_loc, intercept_scale)?;
            theta_indices.push(h.unconstrained_index);
            fixed_effect_names.push("(Intercept)".to_owned());
            (Some(h.var()), Some(h.constrained_index))
        } else {
            (None, None)
        };

        // 2. Fixed-effect slopes (in theta).
        let mut slope_vars = Vec::with_capacity(n_slopes);
        let mut slope_c_indices = Vec::with_capacity(n_slopes);
        for j in 0..n_slopes {
            let col_name = &dm.col_names[j + slope_offset];
            register_unique_param_name(&mut seen_param_names, col_name)?;
            let s_x = predictor_sds[j];
            let prior_sd = compute_auto_slope_sd(family, mult, y_sd, s_x);
            let h = mb.normal(col_name, 0.0, prior_sd)?;
            theta_indices.push(h.unconstrained_index);
            slope_vars.push(h.var());
            slope_c_indices.push(h.constrained_index);
            fixed_effect_names.push(col_name.clone());
        }

        // 3. Family dispersion / residual / degrees-of-freedom parameters (in theta).
        let mut sigma_var: Option<Var> = None;
        let mut nu_var: Option<Var> = None;
        let mut phi_var: Option<Var> = None;
        let mut aux_c_index: Option<usize> = None;
        let mut nu_c_index: Option<usize> = None;

        match family {
            BayesFamily::Gaussian => {
                register_unique_param_name(&mut seen_param_names, "sigma")?;
                let h =
                    register_scale_prior(&mut mb, "sigma", sigma_auto_scale, config.scale_prior)?;
                theta_indices.push(h.unconstrained_index);
                sigma_var = Some(h.var());
                aux_c_index = Some(h.constrained_index);
            }
            BayesFamily::StudentT => {
                register_unique_param_name(&mut seen_param_names, "sigma")?;
                let h_sig =
                    register_scale_prior(&mut mb, "sigma", sigma_auto_scale, config.scale_prior)?;
                theta_indices.push(h_sig.unconstrained_index);
                sigma_var = Some(h_sig.var());
                aux_c_index = Some(h_sig.constrained_index);

                register_unique_param_name(&mut seen_param_names, "nu")?;
                let h_nu = mb.gamma("nu", 2.0, 0.1)?;
                theta_indices.push(h_nu.unconstrained_index);
                nu_var = Some(h_nu.var());
                nu_c_index = Some(h_nu.constrained_index);
            }
            BayesFamily::NegativeBinomial => {
                register_unique_param_name(&mut seen_param_names, "phi")?;
                let h_phi = mb.gamma("phi", 2.0, 0.5)?;
                theta_indices.push(h_phi.unconstrained_index);
                phi_var = Some(h_phi.var());
                aux_c_index = Some(h_phi.constrained_index);
            }
            BayesFamily::Bernoulli | BayesFamily::Binomial | BayesFamily::Poisson => {}
        }

        // Disambiguate multiple RE blocks sharing the same grouping name (S4).
        let mut group_name_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for re in &dm.random_effects {
            *group_name_counts.entry(re.group_name.as_str()).or_insert(0) += 1;
        }
        let re_block_tags: Vec<String> = dm
            .random_effects
            .iter()
            .enumerate()
            .map(|(b, re)| {
                if group_name_counts
                    .get(re.group_name.as_str())
                    .copied()
                    .unwrap_or(0)
                    > 1
                {
                    format!("{}__b{b}", re.group_name)
                } else {
                    re.group_name.clone()
                }
            })
            .collect();

        // 4. Random-effect hyperparameters (SDs & LKJ Cholesky factors) in theta FIRST,
        //    so `theta_indices` and `u_indices` form clean contiguous partitions.
        let mut re_hypers: Vec<ReHyperVars> = Vec::with_capacity(dm.random_effects.len());
        for (re, block_tag) in dm.random_effects.iter().zip(re_block_tags.iter()) {
            let q = re.col_names.len();
            if q == 0 || re.group_levels.is_empty() {
                return Err(SoError::InvalidInput(format!(
                    "random-effect block `{}` has zero terms or zero groups",
                    re.group_name
                )));
            }
            let mut tau_vars = Vec::with_capacity(q);
            let mut hyper_indices = Vec::new();
            for (r, term_name) in re.col_names.iter().enumerate() {
                let col_vals: Vec<f64> = (0..n_obs).map(|i| re.design[(i, r)]).collect();
                validate_finite_slice(&format!("{}::{term_name}", re.group_name), &col_vals)?;
                let col_mean = accurate_mean(&col_vals)?;
                let col_sd = sample_sd(&col_vals, col_mean);
                let base_tau_scale = match family {
                    BayesFamily::Gaussian | BayesFamily::StudentT => y_sd,
                    BayesFamily::Bernoulli
                    | BayesFamily::Binomial
                    | BayesFamily::Poisson
                    | BayesFamily::NegativeBinomial => 1.0,
                };
                let raw_tau_scale = if term_name != "(Intercept)" && col_sd > 0.0 {
                    base_tau_scale / col_sd
                } else {
                    base_tau_scale
                };
                let tau_scale = if raw_tau_scale.is_nan() {
                    1.0
                } else {
                    raw_tau_scale.clamp(1e-12, 1e12)
                };
                let sd_name = format!("sd_{block_tag}__{term_name}");
                register_unique_param_name(&mut seen_param_names, &sd_name)?;
                let h_tau = register_scale_prior(&mut mb, &sd_name, tau_scale, config.scale_prior)?;
                theta_indices.push(h_tau.unconstrained_index);
                hyper_indices.push(h_tau.unconstrained_index);
                tau_vars.push(h_tau.var());
            }

            let lkj_chol = if re.correlated && q >= 2 {
                let lkj_name = format!("chol_corr_{block_tag}");
                for i in 0..q {
                    for j in 0..=i {
                        register_unique_param_name(
                            &mut seen_param_names,
                            &format!("{lkj_name}[{i},{j}]"),
                        )?;
                    }
                }
                let h_lkj = mb.lkj_cholesky(&lkj_name, q, config.lkj_eta)?;
                let u_len = q * (q - 1) / 2;
                for offset_u in 0..u_len {
                    let idx = h_lkj.unconstrained_start + offset_u;
                    theta_indices.push(idx);
                    hyper_indices.push(idx);
                }
                Some(h_lkj.vars)
            } else {
                None
            };

            re_hypers.push(ReHyperVars {
                tau_vars,
                lkj_chol,
                hyper_indices,
            });
        }

        // 5. Random-effect latent variables (in u_indices) — NonCentered or Centered.
        //    Track constrained indices for pointwise log-lik & posterior predictive, and defer
        //    deterministics' exact output indices until all RVs are registered.
        let mut re_u_vars: Vec<Vec<Vec<Var>>> = Vec::with_capacity(dm.random_effects.len());
        let mut random_effect_blocks = Vec::with_capacity(dm.random_effects.len());
        let mut pending_det_re: Vec<(String, Var, usize, usize, usize)> = Vec::new();
        let mut centered_re_c_indices: Vec<Vec<Vec<usize>>> =
            Vec::with_capacity(dm.random_effects.len());

        for (b, ((re, hyper), block_tag)) in dm
            .random_effects
            .iter()
            .zip(re_hypers.iter())
            .zip(re_block_tags.iter())
            .enumerate()
        {
            let n_groups = re.group_levels.len();
            let q = re.col_names.len();
            let mut block_u_indices = Vec::with_capacity(n_groups * q);
            let mut block_effect_vars = Vec::with_capacity(n_groups);
            let mut block_c_indices = Vec::with_capacity(n_groups);

            // Precompute lower-triangular A = diag(tau) * L_Omega for correlated blocks.
            let a_lower: Option<Vec<Var>> = hyper.lkj_chol.as_ref().map(|l_packed| {
                let mut a = Vec::with_capacity(l_packed.len());
                for r in 0..q {
                    for c in 0..=r {
                        let l_rc = l_packed[lower_tri_index(r, c)];
                        a.push(mb.mul(hyper.tau_vars[r], l_rc));
                    }
                }
                a
            });

            for (g, level) in re.group_levels.iter().enumerate() {
                let mut group_vars = Vec::with_capacity(q);
                let mut group_c_idx = Vec::with_capacity(q);

                match config.random_effects_param {
                    RandomEffectsParam::NonCentered => {
                        let mut z_vars = Vec::with_capacity(q);
                        for term_name in &re.col_names {
                            let z_name = format!("z_{block_tag}[{level}]__{term_name}");
                            register_unique_param_name(&mut seen_param_names, &z_name)?;
                            let hz = mb.normal(&z_name, 0.0, 1.0)?;
                            u_indices.push(hz.unconstrained_index);
                            block_u_indices.push(hz.unconstrained_index);
                            z_vars.push(hz.var());
                        }
                        for (r, term_name) in re.col_names.iter().enumerate() {
                            let eff = if let Some(ref a_mat) = a_lower {
                                let mut prod_terms = Vec::with_capacity(r + 1);
                                for (c, &z_c) in z_vars.iter().enumerate().take(r + 1) {
                                    let a_rc = a_mat[lower_tri_index(r, c)];
                                    prod_terms.push(mb.mul(a_rc, z_c));
                                }
                                mb.sum(&prod_terms)
                            } else {
                                mb.mul(hyper.tau_vars[r], z_vars[r])
                            };
                            let det_name = format!("r_{block_tag}[{level}]__{term_name}");
                            register_unique_param_name(&mut seen_param_names, &det_name)?;
                            pending_det_re.push((det_name, eff, b, g, r));
                            group_vars.push(eff);
                            group_c_idx.push(0); // populated after registering deterministics
                        }
                    }
                    RandomEffectsParam::Centered => {
                        if let Some(ref a_mat) = a_lower {
                            // Chain-rule MVN(0, A A^T):
                            // u_r | u_{<r} ~ N(sum_{c<r} A[r, c] * w_c, A[r, r])
                            // where w_c = (u_c - mean_c) / A[c, c].
                            let mut w_vars: Vec<Var> = Vec::with_capacity(q);
                            for (r, term_name) in re.col_names.iter().enumerate() {
                                let u_name = format!("r_{block_tag}[{level}]__{term_name}");
                                register_unique_param_name(&mut seen_param_names, &u_name)?;
                                let a_rr = a_mat[lower_tri_index(r, r)];
                                let (hu, w_r) = if r == 0 {
                                    let hu = mb.normal(&u_name, 0.0, a_rr)?;
                                    let wr = mb.div(hu.var(), a_rr);
                                    (hu, wr)
                                } else {
                                    let mut mu_terms = Vec::with_capacity(r);
                                    for (c, &w_c) in w_vars.iter().enumerate() {
                                        let a_rc = a_mat[lower_tri_index(r, c)];
                                        mu_terms.push(mb.mul(a_rc, w_c));
                                    }
                                    let cond_mean = mb.sum(&mu_terms);
                                    let hu = mb.normal(&u_name, cond_mean, a_rr)?;
                                    let diff = mb.sub(hu.var(), cond_mean);
                                    let wr = mb.div(diff, a_rr);
                                    (hu, wr)
                                };
                                u_indices.push(hu.unconstrained_index);
                                block_u_indices.push(hu.unconstrained_index);
                                group_vars.push(hu.var());
                                group_c_idx.push(hu.constrained_index);
                                w_vars.push(w_r);
                            }
                        } else {
                            for (r, term_name) in re.col_names.iter().enumerate() {
                                let u_name = format!("r_{block_tag}[{level}]__{term_name}");
                                register_unique_param_name(&mut seen_param_names, &u_name)?;
                                let hu = mb.normal(&u_name, 0.0, hyper.tau_vars[r])?;
                                u_indices.push(hu.unconstrained_index);
                                block_u_indices.push(hu.unconstrained_index);
                                group_vars.push(hu.var());
                                group_c_idx.push(hu.constrained_index);
                            }
                        }
                    }
                }

                block_effect_vars.push(group_vars);
                block_c_indices.push(group_c_idx);
            }

            re_u_vars.push(block_effect_vars);
            centered_re_c_indices.push(block_c_indices);
            random_effect_blocks.push(RandomEffectBlockMeta {
                group_name: re.group_name.clone(),
                group_levels: re.group_levels.clone(),
                col_names: re.col_names.clone(),
                correlated: re.correlated,
                u_indices: block_u_indices,
                hyper_indices: hyper.hyper_indices.clone(),
            });
        }

        // 6. Register named deterministics AFTER all RVs:
        //    (a) Original-scale "(Intercept)" = alpha_c - sum_j mean_j * beta_j when centered.
        let mut n_det_before_re = 0usize;
        if center_predictors && let Some(alpha_c) = intercept_var {
            register_unique_param_name(&mut seen_param_names, "(Intercept)")?;
            let mean_dot_beta = mb.linear_combination(&predictor_means, &slope_vars)?;
            let orig_intercept = mb.sub(alpha_c, mean_dot_beta);
            mb.deterministic("(Intercept)", orig_intercept);
            n_det_before_re += 1;
        }

        //    (b) Non-centered random effect deterministics `r_<group>[<level>]__<term>`.
        //        We will compute their constrained output indices right after `mb.compile()`.
        for (det_name, eff_var, _, _, _) in &pending_det_re {
            mb.deterministic(det_name.clone(), *eff_var);
        }

        // 7. Likelihood assembly: use fused primitives when there are no REs and no offset.
        let has_re_or_offset = !dm.random_effects.is_empty() || dm.offset.is_some();
        match family {
            BayesFamily::Gaussian if !has_re_or_offset => {
                let sig = sigma_var.ok_or_else(|| {
                    SoError::NumericalInstability("missing Gaussian sigma".to_owned())
                })?;
                if n_slopes > 0 {
                    mb.observe_linear_normal(
                        "y",
                        x_centered.as_ref(),
                        &slope_vars,
                        intercept_var,
                        sig,
                        &y,
                    )?;
                } else {
                    let alpha = intercept_var.ok_or_else(|| {
                        SoError::InvalidInput(
                            "Gaussian model has no intercept or slopes".to_owned(),
                        )
                    })?;
                    mb.observe_normal("y", alpha, sig, &y)?;
                }
            }
            BayesFamily::Bernoulli if !has_re_or_offset && n_slopes > 0 => {
                mb.observe_linear_bernoulli_logit(
                    "y",
                    x_centered.as_ref(),
                    &slope_vars,
                    intercept_var,
                    &y,
                )?;
            }
            BayesFamily::Poisson if !has_re_or_offset && n_slopes > 0 => {
                mb.observe_linear_poisson_log(
                    "y",
                    x_centered.as_ref(),
                    &slope_vars,
                    intercept_var,
                    &y,
                )?;
            }
            _ => {
                let etas = build_linear_predictor(
                    &mut mb,
                    n_obs,
                    intercept_var,
                    &slope_vars,
                    &x_centered_row_major,
                    n_slopes,
                    dm.offset.as_deref(),
                    &dm.random_effects,
                    &re_u_vars,
                )?;

                match family {
                    BayesFamily::Gaussian => {
                        let sig = sigma_var.ok_or_else(|| {
                            SoError::NumericalInstability("missing Gaussian sigma".to_owned())
                        })?;
                        mb.observe_normal_vec("y", &etas, sig, &y)?;
                    }
                    BayesFamily::StudentT => {
                        let sig = sigma_var.ok_or_else(|| {
                            SoError::NumericalInstability("missing StudentT sigma".to_owned())
                        })?;
                        let nu = nu_var.ok_or_else(|| {
                            SoError::NumericalInstability("missing StudentT nu".to_owned())
                        })?;
                        mb.observe_student_t("y", nu, &etas, sig, &y)?;
                    }
                    BayesFamily::Bernoulli => {
                        mb.observe_bernoulli_logit("y", &etas, &y)?;
                    }
                    BayesFamily::Poisson => {
                        mb.observe_poisson_log("y", &etas, &y)?;
                    }
                    BayesFamily::Binomial => {
                        let trials = binomial_trials.as_ref().ok_or_else(|| {
                            SoError::InvalidInput(
                                "BayesFamily::Binomial missing validated trial counts".to_owned(),
                            )
                        })?;
                        add_binomial_logit_likelihood(&mut mb, &etas, &y, trials);
                    }
                    BayesFamily::NegativeBinomial => {
                        let phi = phi_var.ok_or_else(|| {
                            SoError::NumericalInstability("missing NegativeBinomial phi".to_owned())
                        })?;
                        add_neg_binomial_log_likelihood(&mut mb, &etas, &y, phi);
                    }
                }
            }
        }

        let compiled = mb.compile()?;

        // Finalize constrained output indices for non-centered random effect deterministics.
        let det_base = compiled.constrained_rv_dim() + n_det_before_re;
        for (det_pos, &(_, _, b, g, r)) in pending_det_re.iter().enumerate() {
            centered_re_c_indices[b][g][r] = det_base + det_pos;
        }

        let re_eval_blocks: Vec<ReEvalBlock> = dm
            .random_effects
            .iter()
            .zip(centered_re_c_indices)
            .map(|(re, effect_c_indices)| {
                let q = re.col_names.len();
                let mut design_row_major = Vec::with_capacity(n_obs * q);
                for i in 0..n_obs {
                    for r in 0..q {
                        design_row_major.push(re.design[(i, r)]);
                    }
                }
                ReEvalBlock {
                    group_codes: re.group_codes.clone(),
                    design_row_major,
                    q,
                    effect_c_indices,
                }
            })
            .collect();

        Ok(Self {
            compiled,
            family,
            random_effects_param: config.random_effects_param,
            encoding: dm.encoding,
            kept_rows: dm.kept_rows,
            response: y,
            binomial_trials,
            has_intercept,
            centered_predictors: center_predictors,
            fixed_effect_names,
            predictor_means,
            predictor_sds,
            theta_indices,
            u_indices,
            random_effect_blocks,
            intercept_c_index,
            slope_c_indices,
            aux_c_index,
            nu_c_index,
            x_centered_row_major,
            n_slopes,
            offset: dm.offset,
            re_eval_blocks,
        })
    }

    /// Borrow the compiled [`CompiledBayesModel`] ready for any `so-bayes` inference engine.
    #[inline]
    #[must_use]
    pub const fn compiled(&self) -> &CompiledBayesModel {
        &self.compiled
    }

    /// Consume the formula wrapper and return the underlying [`CompiledBayesModel`].
    #[inline]
    #[must_use]
    pub fn into_compiled(self) -> CompiledBayesModel {
        self.compiled
    }

    /// Return the configured [`BayesFamily`].
    #[inline]
    #[must_use]
    pub const fn family(&self) -> BayesFamily {
        self.family
    }

    /// Return the configured [`RandomEffectsParam`].
    #[inline]
    #[must_use]
    pub const fn random_effects_param(&self) -> RandomEffectsParam {
        self.random_effects_param
    }

    /// Borrow the fitted [`FormulaEncoding`] for out-of-sample alignment.
    #[inline]
    #[must_use]
    pub const fn encoding(&self) -> &FormulaEncoding {
        &self.encoding
    }

    /// Zero-based row indices retained from the input [`TableView`].
    #[inline]
    #[must_use]
    pub fn kept_rows(&self) -> &[usize] {
        &self.kept_rows
    }

    /// Number of retained observations.
    #[inline]
    #[must_use]
    pub fn n_obs(&self) -> usize {
        self.response.len()
    }

    /// Retained response vector $y$.
    #[inline]
    #[must_use]
    pub fn response(&self) -> &[f64] {
        &self.response
    }

    /// Retained Binomial trial counts $n_i$, present iff `family == BayesFamily::Binomial`.
    #[inline]
    #[must_use]
    pub fn binomial_trials(&self) -> Option<&[u64]> {
        self.binomial_trials.as_deref()
    }

    /// Whether the fixed-effects block includes an intercept.
    #[inline]
    #[must_use]
    pub const fn has_intercept(&self) -> bool {
        self.has_intercept
    }

    /// Whether non-intercept fixed-effect predictors were internally mean-centered.
    #[inline]
    #[must_use]
    pub const fn centered_predictors(&self) -> bool {
        self.centered_predictors
    }

    /// Names of fixed-effect parameters (original-scale `"(Intercept)"` + slopes).
    #[inline]
    #[must_use]
    pub fn fixed_effect_names(&self) -> &[String] {
        &self.fixed_effect_names
    }

    /// Training sample means of non-intercept fixed-effect predictors.
    #[inline]
    #[must_use]
    pub fn predictor_means(&self) -> &[f64] {
        &self.predictor_means
    }

    /// Training sample standard deviations of non-intercept fixed-effect predictors.
    #[inline]
    #[must_use]
    pub fn predictor_sds(&self) -> &[f64] {
        &self.predictor_sds
    }

    /// Unconstrained indices of fixed effects, dispersion/residual parameters, and
    /// random-effect variance/correlation hyperparameters ($\theta$).
    #[inline]
    #[must_use]
    pub fn theta_indices(&self) -> &[usize] {
        &self.theta_indices
    }

    /// Unconstrained indices of random-effect latent variables ($u$ or $z$).
    #[inline]
    #[must_use]
    pub fn u_indices(&self) -> &[usize] {
        &self.u_indices
    }

    /// Metadata for each materialized random-effects block.
    #[inline]
    #[must_use]
    pub fn random_effect_blocks(&self) -> &[RandomEffectBlockMeta] {
        &self.random_effect_blocks
    }

    fn eval_eta_for_obs(&self, c_buf: &[f64], alpha: f64, obs: usize) -> f64 {
        let mut eta = alpha;
        let x_base = obs * self.n_slopes;
        for (j, &s_idx) in self.slope_c_indices.iter().enumerate() {
            eta += self.x_centered_row_major[x_base + j] * c_buf[s_idx];
        }
        if let Some(ref off) = self.offset {
            eta += off[obs];
        }
        for blk in &self.re_eval_blocks {
            let g = blk.group_codes[obs];
            let z_base = obs * blk.q;
            for r in 0..blk.q {
                let z_val = blk.design_row_major[z_base + r];
                if z_val != 0.0 {
                    eta += z_val * c_buf[blk.effect_c_indices[g][r]];
                }
            }
        }
        eta
    }

    /// Evaluate exact pointwise observation log-likelihoods `[chain][draw][obs]` across all
    /// six supported families (`Gaussian`, `StudentT`, `Bernoulli`, `Binomial`, `Poisson`,
    /// `NegativeBinomial`).
    ///
    /// # Errors
    ///
    /// Returns a typed [`SoError`] if draw dimensions mismatch or evaluation encounters
    /// non-finite values.
    pub fn eval_pointwise_log_lik(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
    ) -> SoResult<Vec<Vec<Vec<f64>>>> {
        if !matches!(
            self.family,
            BayesFamily::Binomial | BayesFamily::NegativeBinomial
        ) {
            return self.compiled.eval_pointwise_log_lik(unconstrained_draws);
        }

        let n_obs = self.response.len();
        let out_dim = self.compiled.total_output_dim();
        unconstrained_draws
            .par_iter()
            .map(|chain| {
                let mut chain_ll = Vec::with_capacity(chain.len());
                let mut c_buf = vec![0.0_f64; out_dim];
                for z in chain {
                    self.compiled.constrain_draw_into(z, &mut c_buf)?;
                    let mut row = Vec::with_capacity(n_obs);
                    let alpha = self.intercept_c_index.map_or(0.0, |idx| c_buf[idx]);
                    for i in 0..n_obs {
                        let eta = self.eval_eta_for_obs(&c_buf, alpha, i);
                        let ll_i = match self.family {
                            BayesFamily::Binomial => {
                                let trials = self.binomial_trials.as_ref().ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing Binomial trial counts".to_owned(),
                                    )
                                })?;
                                let n_i = trials[i];
                                let k_f = self.response[i];
                                let k_u = k_f as u64;
                                ln_binomial(n_i, k_u) + k_f * eta - (n_i as f64) * softplus(eta)
                            }
                            BayesFamily::NegativeBinomial => {
                                let phi_idx = self.aux_c_index.ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing NegativeBinomial phi index".to_owned(),
                                    )
                                })?;
                                let phi = c_buf[phi_idx];
                                let y_i = self.response[i];
                                let t = eta - phi.ln();
                                lgamma(y_i + phi) - lgamma(phi) - lgamma(y_i + 1.0) + y_i * t
                                    - (y_i + phi) * softplus(t)
                            }
                            _ => 0.0,
                        };
                        if !ll_i.is_finite() {
                            return Err(SoError::NumericalInstability(format!(
                                "non-finite pointwise log-likelihood at observation {i}"
                            )));
                        }
                        row.push(ll_i);
                    }
                    chain_ll.push(row);
                }
                Ok(chain_ll)
            })
            .collect()
    }

    /// Sample posterior predictive observations `y_rep` indexed `[chain][draw][obs]` across
    /// **all six** supported families (`Gaussian`, `StudentT`, `Bernoulli`, `Binomial`,
    /// `Poisson`, `NegativeBinomial`), directly compatible with [`crate::calibration::loo_pit`].
    ///
    /// Uses deterministic per-chain [`SoRng::split_streams`] for bit-identical `1T == 4T`
    /// parallel execution.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `unconstrained_draws` contains zero
    /// draws, or propagates parameter transformation / distribution errors.
    pub fn sample_posterior_predictive(
        &self,
        unconstrained_draws: &[Vec<Vec<f64>>],
        seed: u64,
    ) -> SoResult<Vec<Vec<Vec<f64>>>> {
        let total: usize = unconstrained_draws.iter().map(Vec::len).sum();
        if total == 0 {
            return Err(SoError::InsufficientObservations {
                context: "BayesFormulaModel::sample_posterior_predictive".to_owned(),
                required: 1,
                actual: 0,
            });
        }
        let n_obs = self.response.len();
        let out_dim = self.compiled.total_output_dim();
        let chain_streams = SoRng::seed(seed).split_streams(unconstrained_draws.len());

        unconstrained_draws
            .par_iter()
            .zip(chain_streams.par_iter())
            .map(|(chain, base_stream)| {
                let mut rng = base_stream.clone();
                let mut chain_rep = Vec::with_capacity(chain.len());
                let mut c_buf = vec![0.0_f64; out_dim];
                for z in chain {
                    self.compiled.constrain_draw_into(z, &mut c_buf)?;
                    let alpha = self.intercept_c_index.map_or(0.0, |idx| c_buf[idx]);
                    let mut row = Vec::with_capacity(n_obs);
                    for i in 0..n_obs {
                        let eta = self.eval_eta_for_obs(&c_buf, alpha, i);
                        let y_sim = match self.family {
                            BayesFamily::Gaussian => {
                                let sig = self.aux_c_index.ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing Gaussian sigma index".to_owned(),
                                    )
                                })?;
                                Normal::new(eta, c_buf[sig])?.sample(&mut rng)
                            }
                            BayesFamily::StudentT => {
                                let sig_idx = self.aux_c_index.ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing StudentT sigma index".to_owned(),
                                    )
                                })?;
                                let nu_idx = self.nu_c_index.ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing StudentT nu index".to_owned(),
                                    )
                                })?;
                                let std_t = StudentT::new(c_buf[nu_idx])?;
                                eta + c_buf[sig_idx] * std_t.sample(&mut rng)
                            }
                            BayesFamily::Bernoulli => {
                                let p = expit(eta).clamp(1e-12, 1.0 - 1e-12);
                                Bernoulli::new(p)?.sample(&mut rng) as f64
                            }
                            BayesFamily::Binomial => {
                                let trials = self.binomial_trials.as_ref().ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing Binomial trial counts".to_owned(),
                                    )
                                })?;
                                let p = expit(eta).clamp(1e-12, 1.0 - 1e-12);
                                Binomial::new(trials[i], p)?.sample(&mut rng) as f64
                            }
                            BayesFamily::Poisson => {
                                let lam = eta.clamp(-30.0, 20.0).exp();
                                Poisson::new(lam)?.sample(&mut rng) as f64
                            }
                            BayesFamily::NegativeBinomial => {
                                let phi_idx = self.aux_c_index.ok_or_else(|| {
                                    SoError::NumericalInstability(
                                        "missing NegativeBinomial phi index".to_owned(),
                                    )
                                })?;
                                let phi = c_buf[phi_idx];
                                let mu = eta.clamp(-30.0, 20.0).exp();
                                let p = (phi / (phi + mu)).clamp(1e-12, 1.0 - 1e-12);
                                NegativeBinomial::new(phi, p)?.sample(&mut rng) as f64
                            }
                        };
                        row.push(y_sim);
                    }
                    chain_rep.push(row);
                }
                Ok(chain_rep)
            })
            .collect()
    }

    /// Sample the posterior with dynamic multinomial NUTS ([`sample_nuts`]).
    ///
    /// Automatically populates exact pointwise `log_likelihood` for all 6 families when
    /// `config.compute_log_lik` is `true`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`sample_nuts`] or pointwise log-likelihood evaluation.
    pub fn sample_nuts(&self, config: &NutsConfig) -> SoResult<InferenceData> {
        let idata = sample_nuts(&self.compiled, config)?;
        self.attach_missing_log_lik(idata, config.compute_log_lik)
    }

    /// Sample the posterior with Within-Orbit Adaptive Leapfrog NUTS ([`sample_walnuts`]).
    ///
    /// Automatically populates exact pointwise `log_likelihood` for all 6 families when
    /// `config.compute_log_lik` is `true`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`sample_walnuts`] or pointwise log-likelihood evaluation.
    pub fn sample_walnuts(&self, config: &WalnutsConfig) -> SoResult<InferenceData> {
        let idata = sample_walnuts(&self.compiled, config)?;
        self.attach_missing_log_lik(idata, config.compute_log_lik)
    }

    /// Sample the posterior with unadjusted Microcanonical Langevin Monte Carlo ([`sample_mclmc`]).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`sample_mclmc`] or pointwise log-likelihood evaluation.
    pub fn sample_mclmc(&self, config: &MclmcConfig) -> SoResult<InferenceData> {
        let idata = sample_mclmc(&self.compiled, config)?;
        self.attach_missing_log_lik(idata, config.compute_log_lik)
    }

    /// Fit a dense MAP + Laplace approximation ([`fit_laplace`]).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`fit_laplace`].
    pub fn fit_laplace(&self, config: &LaplaceConfig) -> SoResult<LaplaceResult> {
        fit_laplace(&self.compiled, config)
    }

    /// Fit Mean-Field or Full-Rank ADVI ([`fit_advi`]).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`fit_advi`].
    pub fn fit_advi(&self, config: &AdviConfig) -> SoResult<AdviResult> {
        fit_advi(&self.compiled, config)
    }

    /// Fit single- or multi-path Pathfinder ([`fit_pathfinder`]).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`fit_pathfinder`].
    pub fn fit_pathfinder(&self, config: &PathfinderConfig) -> SoResult<PathfinderResult> {
        fit_pathfinder(&self.compiled, config)
    }

    fn attach_missing_log_lik(
        &self,
        idata: InferenceData,
        compute_log_lik: bool,
    ) -> SoResult<InferenceData> {
        if compute_log_lik && idata.log_likelihood.is_none() {
            let ll = self.eval_pointwise_log_lik(&idata.unconstrained_draws)?;
            Ok(idata.with_log_likelihood(ll))
        } else {
            Ok(idata)
        }
    }
}

// =============================================================================
// Internal Helpers: Validation, Priors, Linear Predictor & Likelihood Builders
// =============================================================================

struct ReHyperVars {
    tau_vars: Vec<Var>,
    lkj_chol: Option<Vec<Var>>,
    hyper_indices: Vec<usize>,
}

fn validate_config(family: BayesFamily, config: &BayesFormulaConfig) -> SoResult<()> {
    if config.missing == MissingPolicy::Propagate {
        return Err(SoError::InvalidInput(
            "BayesFormulaModel refuses MissingPolicy::Propagate; use MissingPolicy::Raise or MissingPolicy::Omit"
                .to_owned(),
        ));
    }
    validate_positive("prior_scale_multiplier", config.prior_scale_multiplier)?;
    validate_positive("lkj_eta", config.lkj_eta)?;
    if family == BayesFamily::Binomial {
        if config.binomial_trials.is_none() && config.binomial_trials_col.is_none() {
            return Err(SoError::InvalidInput(
                "BayesFamily::Binomial requires either `binomial_trials` or `binomial_trials_col`"
                    .to_owned(),
            ));
        }
        if config.binomial_trials.is_some() && config.binomial_trials_col.is_some() {
            return Err(SoError::InvalidInput(
                "BayesFamily::Binomial accepts either `binomial_trials` or `binomial_trials_col`, not both"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn collect_arith_vars(expr: &ArithExpr, out: &mut BTreeSet<String>) {
    match expr {
        ArithExpr::Var(name) => {
            out.insert(name.clone());
        }
        ArithExpr::Literal(_) => {}
        ArithExpr::Unary { expr, .. } => collect_arith_vars(expr, out),
        ArithExpr::Binary { lhs, rhs, .. } => {
            collect_arith_vars(lhs, out);
            collect_arith_vars(rhs, out);
        }
    }
}

fn collect_numeric_factor_vars(factor: &Factor, out: &mut BTreeSet<String>) {
    match factor {
        Factor::Var(v) | Factor::Lag { var: v, .. } | Factor::Diff { var: v, .. } => {
            out.insert(v.clone());
        }
        Factor::Categorical { .. } | Factor::Dot | Factor::SunAb(_) => {}
        Factor::Indicator(spec) => {
            if let Some(var) = &spec.interact_var {
                out.insert(var.clone());
            }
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
        | Factor::NaturalSpline { expr: e, .. } => collect_arith_vars(e, out),
    }
}

fn validate_extra_lossless_i64(
    formula: &Formula,
    table: &TableView<'_>,
    trials_col: Option<&str>,
) -> SoResult<()> {
    let mut numeric_vars: BTreeSet<String> = BTreeSet::new();
    for re in &formula.random_effects {
        for term in &re.terms {
            for factor in &term.factors {
                collect_numeric_factor_vars(factor, &mut numeric_vars);
            }
        }
    }
    for off in &formula.offsets {
        collect_arith_vars(off, &mut numeric_vars);
    }
    if let Some(col) = trials_col {
        numeric_vars.insert(col.to_owned());
    }

    for col_name in &numeric_vars {
        if let Ok(ColumnView::I64(slice)) = table.column(col_name) {
            for (row, &v) in slice.iter().enumerate() {
                if v.unsigned_abs() > MAX_EXACT_F64_INT {
                    return Err(SoError::InvalidInput(format!(
                        "BayesFormulaModel: numeric column `{col_name}` integer value {v} at row {row} exceeds lossless f64 integer range ±2^53"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn extract_binomial_trials_aligned(
    table: &TableView<'_>,
    config: &BayesFormulaConfig,
    kept_rows: &[usize],
) -> SoResult<Vec<f64>> {
    if let Some(ref trials) = config.binomial_trials {
        let mut out = Vec::with_capacity(kept_rows.len());
        for &r in kept_rows {
            let v = *trials.get(r).ok_or_else(|| SoError::DimensionMismatch {
                context: "binomial_trials length".to_owned(),
                expected: table.nrows(),
                actual: trials.len(),
            })?;
            out.push(v);
        }
        return Ok(out);
    }
    if let Some(ref col_name) = config.binomial_trials_col {
        let col = table.column(col_name)?;
        let mut out = Vec::with_capacity(kept_rows.len());
        match col {
            ColumnView::F64(s) => {
                for &r in kept_rows {
                    out.push(s[r]);
                }
            }
            ColumnView::I64(s) => {
                for &r in kept_rows {
                    out.push(s[r] as f64);
                }
            }
            _ => {
                return Err(SoError::InvalidInput(format!(
                    "binomial_trials_col `{col_name}` must be numeric (F64 or I64)"
                )));
            }
        }
        return Ok(out);
    }
    Err(SoError::InvalidInput(
        "BayesFamily::Binomial requires binomial_trials or binomial_trials_col".to_owned(),
    ))
}

fn validate_binomial_outcomes(y: &[f64], trials: &[f64]) -> SoResult<Vec<u64>> {
    validate_finite_slice("binomial_trials", trials)?;
    if y.len() != trials.len() {
        return Err(SoError::DimensionMismatch {
            context: "Binomial y vs trials".to_owned(),
            expected: y.len(),
            actual: trials.len(),
        });
    }
    let mut out = Vec::with_capacity(trials.len());
    for (i, (&yi, &ni)) in y.iter().zip(trials.iter()).enumerate() {
        if ni < 1.0 || ni.fract() != 0.0 || ni > MAX_EXACT_F64_INT_F64 {
            return Err(SoError::InvalidInput(format!(
                "BayesFamily::Binomial: trials[{i}] must be a positive integer <= 2^53, got {ni}"
            )));
        }
        if yi < 0.0 || yi.fract() != 0.0 || yi > ni {
            return Err(SoError::InvalidInput(format!(
                "BayesFamily::Binomial: y[{i}] must be an integer in [0, {ni}], got {yi}"
            )));
        }
        out.push(ni as u64);
    }
    Ok(out)
}

fn validate_family_outcomes(family: BayesFamily, y: &[f64]) -> SoResult<()> {
    match family {
        BayesFamily::Gaussian | BayesFamily::StudentT => Ok(()),
        BayesFamily::Bernoulli => {
            for (i, &yi) in y.iter().enumerate() {
                if yi != 0.0 && yi != 1.0 {
                    return Err(SoError::InvalidInput(format!(
                        "BayesFamily::Bernoulli: y[{i}] must be 0 or 1, got {yi}"
                    )));
                }
            }
            Ok(())
        }
        BayesFamily::Poisson | BayesFamily::NegativeBinomial => {
            for (i, &yi) in y.iter().enumerate() {
                if yi < 0.0 || yi.fract() != 0.0 || yi > MAX_EXACT_F64_INT_F64 {
                    return Err(SoError::InvalidInput(format!(
                        "BayesFamily::{family:?}: y[{i}] must be a non-negative integer <= 2^53, got {yi}"
                    )));
                }
            }
            Ok(())
        }
        BayesFamily::Binomial => Ok(()),
    }
}

fn register_scale_prior(
    mb: &mut ModelBuilder,
    name: &str,
    scale: f64,
    kind: AutoScalePrior,
) -> SoResult<crate::model::RvHandle> {
    let s = scale.clamp(1e-12, 1e12);
    match kind {
        AutoScalePrior::Exponential => mb.exponential(name, 1.0 / s),
        AutoScalePrior::HalfNormal => mb.half_normal(name, s),
        AutoScalePrior::HalfCauchy => mb.half_cauchy(name, s),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper assembling linear predictor from fixed effects, offsets, and random effects"
)]
fn build_linear_predictor(
    mb: &mut ModelBuilder,
    n_obs: usize,
    intercept_var: Option<Var>,
    slope_vars: &[Var],
    x_row_major: &[f64],
    n_slopes: usize,
    offset: Option<&[f64]>,
    re_specs: &[RandomEffectSpec],
    re_u_vars: &[Vec<Vec<Var>>],
) -> SoResult<Vec<Var>> {
    let mut etas = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let mut terms: Vec<Var> = Vec::with_capacity(2 + re_specs.len());
        if let Some(a) = intercept_var {
            terms.push(a);
        }
        if n_slopes > 0 {
            let row = &x_row_major[(i * n_slopes)..((i + 1) * n_slopes)];
            let mut nz_w = Vec::new();
            let mut nz_v = Vec::new();
            for (&w, &v) in row.iter().zip(slope_vars.iter()) {
                if w != 0.0 {
                    nz_w.push(w);
                    nz_v.push(v);
                }
            }
            if !nz_v.is_empty() {
                terms.push(mb.linear_combination(&nz_w, &nz_v)?);
            }
        }
        if let Some(off) = offset {
            let ov = off[i];
            if ov != 0.0 {
                terms.push(mb.constant(ov));
            }
        }
        for (re, block_u) in re_specs.iter().zip(re_u_vars.iter()) {
            let g = re.group_codes[i];
            let q = re.col_names.len();
            for r in 0..q {
                let z_val = re.design[(i, r)];
                if z_val == 0.0 {
                    continue;
                }
                let u_var = block_u[g][r];
                if (z_val - 1.0).abs() == 0.0 {
                    terms.push(u_var);
                } else {
                    let c = mb.constant(z_val);
                    terms.push(mb.mul(c, u_var));
                }
            }
        }
        let eta_i = match terms.len() {
            0 => mb.constant(0.0),
            1 => terms[0],
            _ => mb.sum(&terms),
        };
        etas.push(eta_i);
    }
    Ok(etas)
}

fn add_binomial_logit_likelihood(mb: &mut ModelBuilder, etas: &[Var], y: &[f64], trials: &[u64]) {
    let mut terms = Vec::with_capacity(etas.len());
    for ((&eta, &yi), &ni) in etas.iter().zip(y.iter()).zip(trials.iter()) {
        let comb = mb.constant(ln_binomial(ni, yi as u64));
        let yv = mb.constant(yi);
        let nv = mb.constant(ni as f64);
        let y_eta = mb.mul(yv, eta);
        let sp = mb.softplus(eta);
        let n_sp = mb.mul(nv, sp);
        let t1 = mb.add(comb, y_eta);
        terms.push(mb.sub(t1, n_sp));
    }
    let total = mb.sum(&terms);
    mb.add_potential("binomial_logit_y", total);
}

fn add_neg_binomial_log_likelihood(mb: &mut ModelBuilder, etas: &[Var], y: &[f64], phi: Var) {
    let ln_phi = mb.ln(phi);
    let lg_phi = mb.lgamma(phi);
    let mut terms = Vec::with_capacity(etas.len());
    for (&eta, &yi) in etas.iter().zip(y.iter()) {
        let yv = mb.constant(yi);
        let y_plus_phi = mb.add(yv, phi);
        let lg_yp = mb.lgamma(y_plus_phi);
        let lg_y1 = mb.constant(lgamma(yi + 1.0));
        let t = mb.sub(eta, ln_phi);
        let y_t = mb.mul(yv, t);
        let sp_t = mb.softplus(t);
        let yp_sp = mb.mul(y_plus_phi, sp_t);

        let c1 = mb.sub(lg_yp, lg_phi);
        let c2 = mb.sub(c1, lg_y1);
        let c3 = mb.add(c2, y_t);
        terms.push(mb.sub(c3, yp_sp));
    }
    let total = mb.sum(&terms);
    mb.add_potential("neg_binomial_2_log_y", total);
}

fn register_unique_param_name(seen: &mut BTreeSet<String>, name: &str) -> SoResult<()> {
    if !seen.insert(name.to_owned()) {
        return Err(SoError::InvalidInput(format!(
            "BayesFormulaModel: duplicate parameter name `{name}`; rename conflicting predictor column"
        )));
    }
    Ok(())
}

fn compute_auto_slope_sd(family: BayesFamily, mult: f64, y_sd: f64, s_x: f64) -> f64 {
    let raw = match family {
        BayesFamily::Gaussian | BayesFamily::StudentT => {
            if s_x > 0.0 {
                // Divide y_sd / s_x first so matching extreme scales (e.g. both 1e160) cancel cleanly.
                let ratio = y_sd / s_x;
                if ratio.is_finite() {
                    mult * ratio
                } else {
                    1e12
                }
            } else {
                mult * y_sd
            }
        }
        BayesFamily::Bernoulli
        | BayesFamily::Binomial
        | BayesFamily::Poisson
        | BayesFamily::NegativeBinomial => {
            if s_x > 0.0 {
                mult / s_x
            } else {
                mult
            }
        }
    };
    if raw.is_nan() {
        mult.clamp(1e-12, 1e12)
    } else {
        raw.clamp(1e-12, 1e12)
    }
}

/// Overflow- and underflow-free sample standard deviation (`ddof = 1`) via half-scaled
/// max-deviation normalization across arbitrary `f64` scales (`1e-300..1e300`).
fn sample_sd(xs: &[f64], mean: f64) -> f64 {
    let n = xs.len();
    if n < 2 {
        return 0.0;
    }
    let mut max_half = 0.0_f64;
    for &v in xs {
        let half_dev = (0.5 * v - 0.5 * mean).abs();
        if half_dev > max_half {
            max_half = half_dev;
        }
    }
    if max_half == 0.0 || !max_half.is_finite() {
        return 0.0;
    }
    let inv_max = 1.0 / max_half;
    let mut ss = 0.0_f64;
    for &v in xs {
        let u = (0.5 * v - 0.5 * mean) * inv_max;
        ss += u * u;
    }
    2.0 * max_half * (ss / ((n - 1) as f64)).sqrt()
}

fn median_slice(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Helper to check whether `theta_indices` and `u_indices` partition `0..dim` cleanly
/// (useful for downstream callers and tests).
#[cfg(test)]
fn is_exact_partition(dim: usize, theta: &[usize], u: &[usize]) -> bool {
    if theta.len() + u.len() != dim {
        return false;
    }
    let mut seen = BTreeSet::new();
    for &i in theta.iter().chain(u.iter()) {
        if i >= dim || !seen.insert(i) {
            return false;
        }
    }
    seen.len() == dim
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::{psis_loo, summarize};
    use crate::mcmc::MassMatrixKind;
    use crate::model::LogDensity;
    use so_core::{OwnedColumn, SoRng, Table};
    use so_linalg::{CholeskySolver, SymEigSolver, col_ref_from_slice};

    fn fast_nuts_cfg(seed: u64) -> NutsConfig {
        NutsConfig {
            n_chains: 2,
            n_warmup: 250,
            n_draws: 300,
            mass_matrix: MassMatrixKind::FisherDiag,
            seed,
            ..NutsConfig::default()
        }
    }

    #[test]
    fn formula_model_all_six_families_fit_and_recover_truth() {
        let mut rng = SoRng::seed(101);
        let n = 60;
        let x: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
            .collect();

        // 1. Gaussian: y = 1.5 + 2.0 * x + N(0, 0.5^2)
        let y_gauss: Vec<f64> = x
            .iter()
            .map(|&xi| 1.5 + 2.0 * xi + 0.5 * rng.standard_normal())
            .collect();
        let tbl_g = Table::from_columns([
            ("y", OwnedColumn::F64(y_gauss)),
            ("x", OwnedColumn::F64(x.clone())),
        ])
        .expect("gauss table");
        let fm_g = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_g.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("gauss formula model");
        assert!(fm_g.centered_predictors());
        assert!(is_exact_partition(
            fm_g.compiled().unconstrained_dim(),
            fm_g.theta_indices(),
            fm_g.u_indices()
        ));
        let id_g = fm_g.sample_nuts(&fast_nuts_cfg(11)).expect("gauss nuts");
        let sum_g = summarize(&id_g, 0.94).expect("gauss summary");
        let alpha_g = sum_g.get("(Intercept)").expect("intercept").mean;
        let beta_g = sum_g.get("x").expect("x").mean;
        assert!((alpha_g - 1.5).abs() < 0.3, "alpha_g={alpha_g}");
        assert!((beta_g - 2.0).abs() < 0.25, "beta_g={beta_g}");
        assert!(id_g.log_likelihood.is_some());

        // 2. StudentT: heavy-tailed y = 1.0 - 1.2 * x + t_4(0, 0.4)
        let y_t: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let outlier = if i == 5 { 4.5 } else { 0.0 };
                1.0 - 1.2 * xi + 0.4 * rng.standard_normal() + outlier
            })
            .collect();
        let tbl_t = Table::from_columns([
            ("y", OwnedColumn::F64(y_t)),
            ("x", OwnedColumn::F64(x.clone())),
        ])
        .expect("student_t table");
        let fm_t = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_t.as_view(),
            BayesFamily::StudentT,
            &BayesFormulaConfig::default(),
        )
        .expect("student_t model");
        let id_t = fm_t
            .sample_nuts(&fast_nuts_cfg(12))
            .expect("student_t nuts");
        let sum_t = summarize(&id_t, 0.94).expect("student_t summary");
        let beta_t = sum_t.get("x").expect("x").mean;
        assert!((beta_t - (-1.2)).abs() < 0.35, "beta_t={beta_t}");
        assert!(sum_t.get("nu").expect("nu").mean > 0.5);

        // 3. Bernoulli: logit(p) = -0.3 + 1.4 * x
        let y_bern: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let p = so_special::expit(-0.3 + 1.4 * xi);
                if rng.next_f64() < p { 1.0 } else { 0.0 }
            })
            .collect();
        let tbl_b = Table::from_columns([
            ("y", OwnedColumn::F64(y_bern)),
            ("x", OwnedColumn::F64(x.clone())),
        ])
        .expect("bernoulli table");
        let fm_b = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_b.as_view(),
            BayesFamily::Bernoulli,
            &BayesFormulaConfig::default(),
        )
        .expect("bernoulli model");
        let id_b = fm_b
            .sample_nuts(&fast_nuts_cfg(13))
            .expect("bernoulli nuts");
        let sum_b = summarize(&id_b, 0.94).expect("bernoulli summary");
        assert!(sum_b.get("x").expect("x").mean > 0.4);

        // 4. Binomial: k ~ Bin(10, expit(0.2 + 0.9 * x))
        let trials_vec = vec![10.0; n];
        let y_bin: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let p = so_special::expit(0.2 + 0.9 * xi);
                let mut s = 0.0;
                for _ in 0..10 {
                    if rng.next_f64() < p {
                        s += 1.0;
                    }
                }
                s
            })
            .collect();
        let tbl_bin = Table::from_columns([
            ("y", OwnedColumn::F64(y_bin)),
            ("x", OwnedColumn::F64(x.clone())),
            ("n_trials", OwnedColumn::F64(trials_vec)),
        ])
        .expect("binomial table");
        let cfg_bin = BayesFormulaConfig {
            binomial_trials_col: Some("n_trials".to_owned()),
            ..BayesFormulaConfig::default()
        };
        let fm_bin = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_bin.as_view(),
            BayesFamily::Binomial,
            &cfg_bin,
        )
        .expect("binomial model");
        let id_bin = fm_bin
            .sample_nuts(&fast_nuts_cfg(14))
            .expect("binomial nuts");
        let sum_bin = summarize(&id_bin, 0.94).expect("binomial summary");
        let beta_bin = sum_bin.get("x").expect("x").mean;
        assert!((beta_bin - 0.9).abs() < 0.35, "beta_bin={beta_bin}");
        let loo_bin = psis_loo(id_bin.log_likelihood.as_ref().expect("binomial log_lik"))
            .expect("binomial psis_loo");
        assert!(loo_bin.elpd_loo.is_finite());

        // 5. Poisson: y ~ Poisson(exp(0.5 + 0.6 * x))
        let y_pois: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let lam = (0.5 + 0.6 * xi).exp();
                let dist = so_dist::Poisson::new(lam).expect("poisson");
                use so_dist::DiscreteDist;
                dist.sample(&mut rng) as f64
            })
            .collect();
        let tbl_p = Table::from_columns([
            ("y", OwnedColumn::F64(y_pois)),
            ("x", OwnedColumn::F64(x.clone())),
        ])
        .expect("poisson table");
        let fm_p = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_p.as_view(),
            BayesFamily::Poisson,
            &BayesFormulaConfig::default(),
        )
        .expect("poisson model");
        let id_p = fm_p.sample_nuts(&fast_nuts_cfg(15)).expect("poisson nuts");
        let sum_p = summarize(&id_p, 0.94).expect("poisson summary");
        let beta_p = sum_p.get("x").expect("x").mean;
        assert!((beta_p - 0.6).abs() < 0.25, "beta_p={beta_p}");

        // 6. NegativeBinomial: overdispersed counts y ~ NB2(exp(1.0 + 0.5 * x), phi=3.0)
        let y_nb: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mu = (1.0 + 0.5 * xi).exp();
                let phi = 3.0;
                // Gamma-Poisson mixture: lambda ~ Gamma(phi, rate = phi/mu), y ~ Poisson(lambda)
                use so_dist::{ContinuousDist, DiscreteDist};
                let lam = so_dist::Gamma::new(phi, phi / mu)
                    .expect("gamma")
                    .sample(&mut rng)
                    .max(1e-8);
                so_dist::Poisson::new(lam)
                    .expect("poisson")
                    .sample(&mut rng) as f64
            })
            .collect();
        let tbl_nb =
            Table::from_columns([("y", OwnedColumn::F64(y_nb)), ("x", OwnedColumn::F64(x))])
                .expect("nb table");
        let fm_nb = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_nb.as_view(),
            BayesFamily::NegativeBinomial,
            &BayesFormulaConfig::default(),
        )
        .expect("nb model");
        let id_nb = fm_nb.sample_nuts(&fast_nuts_cfg(16)).expect("nb nuts");
        let sum_nb = summarize(&id_nb, 0.94).expect("nb summary");
        let beta_nb = sum_nb.get("x").expect("x").mean;
        assert!((beta_nb - 0.5).abs() < 0.4, "beta_nb={beta_nb}");
        assert!(sum_nb.get("phi").expect("phi").mean > 0.2);
        let loo_nb =
            psis_loo(id_nb.log_likelihood.as_ref().expect("nb log_lik")).expect("nb psis_loo");
        assert!(loo_nb.elpd_loo.is_finite());
    }

    /// Evaluate the exact marginal Laplace log-likelihood at fixed outer `theta` by
    /// Newton-solving the inner latent mode `u_hat(theta)` on `u_indices`.
    fn eval_marginal_laplace_at(fm: &BayesFormulaModel, theta: &[f64]) -> (f64, f64) {
        let model = fm.compiled();
        let d = model.unconstrained_dim();
        let u_idx = fm.u_indices();
        let t_idx = fm.theta_indices();
        let du = u_idx.len();

        let mut full = vec![0.0_f64; d];
        for (&ti, &tv) in t_idx.iter().zip(theta.iter()) {
            full[ti] = tv;
        }
        let mut grad = vec![0.0_f64; d];
        for _ in 0..40 {
            let _ = model
                .logp_and_grad(&full, &mut grad)
                .expect("logp_and_grad");
            let mut max_g = 0.0_f64;
            let mut g_u = vec![0.0_f64; du];
            for (k, &ui) in u_idx.iter().enumerate() {
                g_u[k] = grad[ui];
                max_g = max_g.max(grad[ui].abs());
            }
            if max_g < 1e-12 {
                break;
            }
            let h_full = model.hessian(&full).expect("hessian");
            let mut h_uu = Mat::<f64>::zeros(du, du);
            for a in 0..du {
                for b in 0..du {
                    h_uu[(a, b)] = -h_full[(u_idx[a], u_idx[b])];
                }
            }
            let chol = CholeskySolver::factor(h_uu.as_ref()).expect("SPD H_uu");
            let step = chol.solve(col_ref_from_slice(&g_u)).expect("solve step");
            for (k, &ui) in u_idx.iter().enumerate() {
                full[ui] += step[k];
            }
        }
        let lp = model.logp(&full).expect("lp at mode");
        let h_full = model.hessian(&full).expect("hessian at mode");
        let mut h_uu = Mat::<f64>::zeros(du, du);
        for a in 0..du {
            for b in 0..du {
                h_uu[(a, b)] = -h_full[(u_idx[a], u_idx[b])];
            }
        }
        let chol = CholeskySolver::factor(h_uu.as_ref()).expect("SPD H_uu final");
        let log_det = chol.log_det();
        let eig = SymEigSolver::factor(h_uu.as_ref()).expect("symeig H_uu");
        let min_eig = eig
            .eigenvalues()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let la = lp + 0.5 * (du as f64) * (2.0 * std::f64::consts::PI).ln() - 0.5 * log_det;
        (la, min_eig)
    }

    #[test]
    fn random_effects_ncp_cp_equivalence_and_tau_zero_nonsingularity_i2() {
        // ADR-008 Invariance I2:
        // 1. NCP == CP marginal Laplace identity to <= 1e-11 on Poisson & Gaussian (1 | g) and (1 + x | g).
        // 2. NonCentered remains strictly nonsingular (min_eig >= 0.99) at tau = 1e-15.
        // 3. NUTS posterior agreement between NCP and CP.
        let mut rng = SoRng::seed(2026);
        let n_groups = 6;
        let per_group = 8;
        let n = n_groups * per_group;
        let mut grp = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        let mut y_pois = Vec::with_capacity(n);
        let group_effects = [-0.6, -0.3, 0.0, 0.2, 0.4, 0.5];
        for g in 0..n_groups {
            for k in 0..per_group {
                grp.push(format!("g{g}"));
                let xi = -1.0 + 2.0 * (k as f64) / ((per_group - 1) as f64);
                x.push(xi);
                let eta = 0.7 + 0.4 * xi + group_effects[g];
                use so_dist::DiscreteDist;
                let yi = so_dist::Poisson::new(eta.exp())
                    .expect("poisson")
                    .sample(&mut rng) as f64;
                y_pois.push(yi);
            }
        }
        let grp_refs: Vec<&str> = grp.iter().map(String::as_str).collect();
        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(y_pois)),
            ("x", OwnedColumn::F64(x)),
            ("g", OwnedColumn::from_strings(&grp_refs)),
        ])
        .expect("mixed table");

        // (a) Uncorrelated random intercept `(1 | g)`
        let cfg_ncp = BayesFormulaConfig {
            random_effects_param: RandomEffectsParam::NonCentered,
            ..BayesFormulaConfig::default()
        };
        let cfg_cp = BayesFormulaConfig {
            random_effects_param: RandomEffectsParam::Centered,
            ..BayesFormulaConfig::default()
        };
        let fm_ncp = BayesFormulaModel::from_formula(
            "y ~ x + (1 | g)",
            &tbl.as_view(),
            BayesFamily::Poisson,
            &cfg_ncp,
        )
        .expect("ncp model");
        let fm_cp = BayesFormulaModel::from_formula(
            "y ~ x + (1 | g)",
            &tbl.as_view(),
            BayesFamily::Poisson,
            &cfg_cp,
        )
        .expect("cp model");

        assert_eq!(fm_ncp.theta_indices(), fm_cp.theta_indices());
        assert_eq!(fm_ncp.u_indices(), fm_cp.u_indices());
        assert_eq!(fm_ncp.u_indices().len(), n_groups);
        assert!(is_exact_partition(
            fm_ncp.compiled().unconstrained_dim(),
            fm_ncp.theta_indices(),
            fm_ncp.u_indices()
        ));

        // Exact marginal Laplace identity at moderate tau = exp(-0.5)
        let theta_test = [0.6, 0.35, -0.5];
        let (la_ncp, _) = eval_marginal_laplace_at(&fm_ncp, &theta_test);
        let (la_cp, _) = eval_marginal_laplace_at(&fm_cp, &theta_test);
        assert!(
            (la_ncp - la_cp).abs() <= 1e-11,
            "I2 (1|g) NCP vs CP marginal Laplace mismatch: {la_ncp} vs {la_cp}"
        );

        // Nonsingularity of NonCentered at tau = 1e-15 (ln(tau) = ln(1e-15))
        let theta_tiny_tau = [0.6, 0.35, 1e-15_f64.ln()];
        let (la_tiny, min_eig_tiny) = eval_marginal_laplace_at(&fm_ncp, &theta_tiny_tau);
        assert!(la_tiny.is_finite(), "NCP LA must be finite at tau=1e-15");
        assert!(
            min_eig_tiny >= 0.99,
            "NCP H_zz must stay nonsingular at tau=1e-15, got min_eig={min_eig_tiny}"
        );

        // (b) Correlated random intercept + slope `(1 + x | g)` exact NCP == CP identity
        let fm_corr_ncp = BayesFormulaModel::from_formula(
            "y ~ x + (1 + x | g)",
            &tbl.as_view(),
            BayesFamily::Poisson,
            &cfg_ncp,
        )
        .expect("corr ncp");
        let fm_corr_cp = BayesFormulaModel::from_formula(
            "y ~ x + (1 + x | g)",
            &tbl.as_view(),
            BayesFamily::Poisson,
            &cfg_cp,
        )
        .expect("corr cp");
        // theta = [alpha_c, beta_x, ln(tau_0), ln(tau_1), lkj_unconstrained]
        let theta_corr = [0.6, 0.35, -0.4, -0.7, 0.3];
        let (la_c_ncp, _) = eval_marginal_laplace_at(&fm_corr_ncp, &theta_corr);
        let (la_c_cp, _) = eval_marginal_laplace_at(&fm_corr_cp, &theta_corr);
        assert!(
            (la_c_ncp - la_c_cp).abs() <= 1e-11,
            "I2 (1+x|g) NCP vs CP marginal Laplace mismatch: {la_c_ncp} vs {la_c_cp}"
        );

        // (c) NUTS posterior agreement between NCP and CP on `(1 | g)`
        let nuts_cfg = NutsConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 400,
            target_accept: 0.90,
            seed: 77,
            ..NutsConfig::default()
        };
        let id_ncp = fm_ncp.sample_nuts(&nuts_cfg).expect("ncp nuts");
        let id_cp = fm_cp.sample_nuts(&nuts_cfg).expect("cp nuts");
        let s_ncp = summarize(&id_ncp, 0.94).expect("ncp sum");
        let s_cp = summarize(&id_cp, 0.94).expect("cp sum");
        let bx_ncp = s_ncp.get("x").expect("x ncp").mean;
        let bx_cp = s_cp.get("x").expect("x cp").mean;
        let a_ncp = s_ncp.get("(Intercept)").expect("int ncp").mean;
        let a_cp = s_cp.get("(Intercept)").expect("int cp").mean;
        assert!(
            (bx_ncp - bx_cp).abs() < 0.08,
            "NCP vs CP slope mismatch: {bx_ncp} vs {bx_cp}"
        );
        assert!(
            (a_ncp - a_cp).abs() < 0.12,
            "NCP vs CP intercept mismatch: {a_ncp} vs {a_cp}"
        );
    }

    #[test]
    fn formula_model_n6_refusals_hygiene() {
        // ADR-008 N6:
        // 1. MissingPolicy::Propagate -> InvalidInput
        let tbl_ok = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("ok table");
        let cfg_prop = BayesFormulaConfig {
            missing: MissingPolicy::Propagate,
            ..BayesFormulaConfig::default()
        };
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_ok.as_view(),
                BayesFamily::Gaussian,
                &cfg_prop
            ),
            Err(SoError::InvalidInput(_))
        ));

        // 2. ±Inf in y, x, group, offset even under MissingPolicy::Omit -> NonFiniteInput
        let cfg_omit = BayesFormulaConfig {
            missing: MissingPolicy::Omit,
            ..BayesFormulaConfig::default()
        };
        let tbl_inf_y = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, f64::INFINITY, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("inf y");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_inf_y.as_view(),
                BayesFamily::Gaussian,
                &cfg_omit
            ),
            Err(SoError::NonFiniteInput { .. })
        ));

        let tbl_inf_x = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            (
                "x",
                OwnedColumn::F64(vec![0.0, f64::NEG_INFINITY, 2.0, 3.0]),
            ),
        ])
        .expect("inf x");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_inf_x.as_view(),
                BayesFamily::Gaussian,
                &cfg_omit
            ),
            Err(SoError::NonFiniteInput { .. })
        ));

        let tbl_inf_g = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
            ("g", OwnedColumn::F64(vec![1.0, 1.0, f64::INFINITY, 2.0])),
        ])
        .expect("inf g");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x + (1 | g)",
                &tbl_inf_g.as_view(),
                BayesFamily::Gaussian,
                &cfg_omit
            ),
            Err(SoError::NonFiniteInput { .. })
        ));

        let tbl_inf_off = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
            (
                "off",
                OwnedColumn::F64(vec![0.0, 0.0, f64::NEG_INFINITY, 0.0]),
            ),
        ])
        .expect("inf off");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x + offset(off)",
                &tbl_inf_off.as_view(),
                BayesFamily::Gaussian,
                &cfg_omit
            ),
            Err(SoError::NonFiniteInput { .. })
        ));

        // 3. Lossy i64 > 2^53 -> InvalidInput (in main x AND in offset/RE)
        let huge_i64: i64 = (1_i64 << 53) + 1;
        let tbl_i64 = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::I64(vec![1, 2, huge_i64, 4])),
        ])
        .expect("i64 table");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_i64.as_view(),
                BayesFamily::Gaussian,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));

        let tbl_i64_off = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
            ("off", OwnedColumn::I64(vec![0, 0, huge_i64, 0])),
        ])
        .expect("i64 off table");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x + offset(off)",
                &tbl_i64_off.as_view(),
                BayesFamily::Gaussian,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));

        // 4. Negative Poisson / NegativeBinomial counts -> InvalidInput
        let tbl_neg_cnt = Table::from_columns([
            ("y", OwnedColumn::F64(vec![0.0, 2.0, -1.0, 3.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("neg count");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_neg_cnt.as_view(),
                BayesFamily::Poisson,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_neg_cnt.as_view(),
                BayesFamily::NegativeBinomial,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));

        // 5. Out-of-range Bernoulli & Binomial outcomes -> InvalidInput
        let tbl_bad_bern = Table::from_columns([
            ("y", OwnedColumn::F64(vec![0.0, 1.0, 0.5, 1.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("bad bern");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_bad_bern.as_view(),
                BayesFamily::Bernoulli,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));

        let tbl_bad_bin = Table::from_columns([
            ("y", OwnedColumn::F64(vec![0.0, 3.0, 6.0, 1.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
            ("n", OwnedColumn::F64(vec![5.0, 5.0, 5.0, 5.0])),
        ])
        .expect("bad bin");
        let cfg_bin = BayesFormulaConfig {
            binomial_trials_col: Some("n".to_owned()),
            ..BayesFormulaConfig::default()
        };
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ x",
                &tbl_bad_bin.as_view(),
                BayesFamily::Binomial,
                &cfg_bin
            ),
            Err(SoError::InvalidInput(_))
        ));

        // 6. MissingPolicy::Omit cleanly drops NaN rows and preserves valid inference
        let tbl_nan = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, f64::NAN, 3.0, 4.0, 5.0])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0, 4.0])),
        ])
        .expect("nan table");
        let fm_omit = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_nan.as_view(),
            BayesFamily::Gaussian,
            &cfg_omit,
        )
        .expect("omit nan");
        assert_eq!(fm_omit.kept_rows(), &[0, 2, 3, 4]);
        assert_eq!(fm_omit.n_obs(), 4);

        // 7. Lossy i64 > 2^53 inside random-effect slope `(1 + x | g)` -> InvalidInput
        let tbl_i64_re = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::I64(vec![1, 2, huge_i64, 4])),
            ("g", OwnedColumn::from_strings(&["a", "a", "b", "b"])),
        ])
        .expect("i64 re table");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ 1 + (1 + x | g)",
                &tbl_i64_re.as_view(),
                BayesFamily::Gaussian,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));
    }

    #[test]
    fn formula_model_walnuts_laplace_advi_offset_uncorrelated_re_and_nb2_exact_logpmf() {
        let mut rng = SoRng::seed(555);
        let n = 40;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let off: Vec<f64> = (0..n).map(|i| 0.2 * ((i % 3) as f64)).collect();
        let g_labels: Vec<String> = (0..n).map(|i| format!("g{}", i % 4)).collect();
        let g_refs: Vec<&str> = g_labels.iter().map(String::as_str).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(off.iter())
            .map(|(&xi, &oi)| 1.0 + 1.5 * xi + oi + 0.5 * rng.standard_normal())
            .collect();

        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("x", OwnedColumn::F64(x.clone())),
            ("off", OwnedColumn::F64(off)),
            ("g", OwnedColumn::from_strings(&g_refs)),
        ])
        .expect("offset + re table");

        // Uncorrelated random intercept + slope `(1 + x || g)` + offset
        let fm = BayesFormulaModel::from_formula(
            "y ~ x + offset(off) + (1 + x || g)",
            &tbl.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("uncorrelated re + offset");
        assert!(!fm.random_effect_blocks()[0].correlated);
        assert_eq!(fm.u_indices().len(), 8); // 4 groups * 2 terms

        // WALNUTS convenience entrypoint
        let w_cfg = WalnutsConfig {
            n_chains: 2,
            n_warmup: 150,
            n_draws: 150,
            seed: 91,
            ..WalnutsConfig::default()
        };
        let id_w = fm.sample_walnuts(&w_cfg).expect("walnuts");
        assert_eq!(id_w.n_chains, 2);
        assert_eq!(id_w.n_draws, 150);

        // Laplace & ADVI convenience entrypoints on simple Gaussian formula
        let fm_simple = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("simple gauss");
        let lap = fm_simple
            .fit_laplace(&LaplaceConfig {
                n_draws: 100,
                seed: 92,
                ..LaplaceConfig::default()
            })
            .expect("laplace");
        assert!(lap.log_marginal_likelihood.is_finite());

        let advi = fm_simple
            .fit_advi(&AdviConfig {
                max_iter: 400,
                n_draws: 100,
                seed: 93,
                ..AdviConfig::default()
            })
            .expect("advi");
        assert!(advi.final_elbo.is_finite());

        // Exact NB2 log-PMF parity against so_dist::NegativeBinomial::log_pmf
        let y_counts = vec![0.0, 1.0, 4.0, 12.0];
        let x_small = vec![0.0, 0.5, 1.0, 1.5];
        let tbl_nb = Table::from_columns([
            ("y", OwnedColumn::F64(y_counts.clone())),
            ("x", OwnedColumn::F64(x_small.clone())),
        ])
        .expect("nb small");
        let cfg_nc = BayesFormulaConfig {
            center_predictors: false,
            ..BayesFormulaConfig::default()
        };
        let fm_nb = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_nb.as_view(),
            BayesFamily::NegativeBinomial,
            &cfg_nc,
        )
        .expect("nb small model");
        // Unconstrained z = [intercept, slope, ln(phi)]
        let alpha = 0.5;
        let beta = 0.8;
        let phi = 2.5_f64;
        let z = vec![alpha, beta, phi.ln()];
        let ll = fm_nb
            .eval_pointwise_log_lik(&[vec![z]])
            .expect("nb pointwise log_lik");
        for i in 0..y_counts.len() {
            let mu = (alpha + beta * x_small[i]).exp();
            // so_dist::NegativeBinomial::new(r, p) has mean r*(1-p)/p => p = r / (r + mu)
            let p = phi / (phi + mu);
            use so_dist::DiscreteDist;
            let expected = so_dist::NegativeBinomial::new(phi, p)
                .expect("nb dist")
                .log_pmf(y_counts[i] as i64);
            assert!(
                (ll[0][0][i] - expected).abs() < 1e-12,
                "NB2 log-PMF mismatch at i={i}: got={} vs expected={expected}",
                ll[0][0][i]
            );
        }
    }

    #[test]
    fn round1_s1_s4_s5_extreme_scales_unique_names_and_posterior_predictive_loo_pit() {
        use crate::calibration::loo_pit_discrete;

        // S1a: Extreme 1e160 scale on y (and both y & x) must construct cleanly with finite priors.
        let tbl_160_y = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1e160, 2e160, 3e160, 4e160])),
            ("x", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("1e160 y table");
        let fm_160_y = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_160_y.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("S1a 1e160 y must not fail");
        assert!(fm_160_y.predictor_sds()[0].is_finite());

        let tbl_160_both = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1e160, 2e160, 3e160, 4e160])),
            ("x", OwnedColumn::F64(vec![1e160, 2e160, 3e160, 4e160])),
        ])
        .expect("1e160 both table");
        let fm_160_both = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_160_both.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("S1a 1e160 both must not NaN");
        assert!(fm_160_both.predictor_sds()[0] > 1e159);

        // S1b: Extreme 1e-170 scale on x must not underflow predictor_sds to 0.0.
        let tbl_tiny_x = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("x", OwnedColumn::F64(vec![1e-170, 2e-170, 3e-170, 4e-170])),
        ])
        .expect("1e-170 x table");
        let fm_tiny_x = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_tiny_x.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("S1b 1e-170 x must construct");
        assert!(
            fm_tiny_x.predictor_sds()[0] > 1e-171,
            "S1b predictor_sd underflowed: {}",
            fm_tiny_x.predictor_sds()[0]
        );

        // S4a: Predictor colliding with auxiliary parameter name `sigma` must be refused.
        let tbl_collide = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0])),
            ("sigma", OwnedColumn::F64(vec![0.0, 1.0, 2.0, 3.0])),
        ])
        .expect("collide table");
        assert!(matches!(
            BayesFormulaModel::from_formula(
                "y ~ sigma",
                &tbl_collide.as_view(),
                BayesFamily::Gaussian,
                &BayesFormulaConfig::default()
            ),
            Err(SoError::InvalidInput(_))
        ));

        // S4b: Multiple RE blocks sharing the same grouping column `g` get disambiguated unique names.
        let tbl_multi_re = Table::from_columns([
            ("y", OwnedColumn::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("x1", OwnedColumn::F64(vec![0.1, 0.4, 0.2, 0.9, 0.5, 0.8])),
            ("x2", OwnedColumn::F64(vec![1.0, 0.5, 1.5, 0.2, 0.7, 1.2])),
            ("z", OwnedColumn::F64(vec![0.3, 0.8, 0.1, 0.6, 0.4, 0.9])),
            (
                "g",
                OwnedColumn::from_strings(&["a", "a", "b", "b", "c", "c"]),
            ),
        ])
        .expect("multi re table");
        let fm_multi = BayesFormulaModel::from_formula(
            "y ~ x1 + x2 + (1 + x1 | g) + (0 + x2 + z | g)",
            &tbl_multi_re.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("S4b disambiguated multi-RE blocks");
        let pnames = fm_multi.compiled().param_names();
        let unique: BTreeSet<&str> = pnames.iter().map(String::as_str).collect();
        assert_eq!(
            unique.len(),
            pnames.len(),
            "S4b parameter names must be strictly unique: {pnames:?}"
        );

        // S5: End-to-end BayesFormulaModel -> sample_posterior_predictive -> loo_pit on
        // Binomial and NegativeBinomial (plus 1T == 4T determinism).
        let mut rng = SoRng::seed(2027);
        let n = 30;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let trials = vec![8.0; n];
        let y_bin: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let p = expit(0.2 + 0.7 * xi);
                Binomial::new(8, p).expect("bin").sample(&mut rng) as f64
            })
            .collect();
        let tbl_bin = Table::from_columns([
            ("y", OwnedColumn::F64(y_bin)),
            ("x", OwnedColumn::F64(x.clone())),
            ("n_trials", OwnedColumn::F64(trials)),
        ])
        .expect("bin table");
        let fm_bin = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_bin.as_view(),
            BayesFamily::Binomial,
            &BayesFormulaConfig {
                binomial_trials_col: Some("n_trials".to_owned()),
                ..BayesFormulaConfig::default()
            },
        )
        .expect("bin model");
        let id_bin = fm_bin.sample_nuts(&fast_nuts_cfg(501)).expect("bin nuts");
        let y_rep_bin = fm_bin
            .sample_posterior_predictive(&id_bin.unconstrained_draws, 9001)
            .expect("S5 bin ppc");
        let pit_bin = loo_pit_discrete(
            fm_bin.response(),
            &y_rep_bin,
            id_bin.log_likelihood.as_ref().expect("bin ll"),
            9002,
            0.05,
        )
        .expect("S5 bin loo_pit");
        assert_eq!(pit_bin.u_values.len(), n);
        assert!(pit_bin.ecdf_p_value.is_finite());

        // NegativeBinomial end-to-end sample_posterior_predictive -> loo_pit + 1T == 4T
        let y_nb: Vec<f64> = x
            .iter()
            .map(|&xi| {
                let mu = (0.8 + 0.5 * xi).exp();
                let phi = 3.0;
                NegativeBinomial::new(phi, phi / (phi + mu))
                    .expect("nb")
                    .sample(&mut rng) as f64
            })
            .collect();
        let tbl_nb =
            Table::from_columns([("y", OwnedColumn::F64(y_nb)), ("x", OwnedColumn::F64(x))])
                .expect("nb table");
        let fm_nb = BayesFormulaModel::from_formula(
            "y ~ x",
            &tbl_nb.as_view(),
            BayesFamily::NegativeBinomial,
            &BayesFormulaConfig::default(),
        )
        .expect("nb model");
        let id_nb = fm_nb.sample_nuts(&fast_nuts_cfg(502)).expect("nb nuts");
        let pool_1t = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1T");
        let pool_4t = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4T");
        let ppc_1t = pool_1t
            .install(|| fm_nb.sample_posterior_predictive(&id_nb.unconstrained_draws, 7777))
            .expect("nb ppc 1T");
        let ppc_4t = pool_4t
            .install(|| fm_nb.sample_posterior_predictive(&id_nb.unconstrained_draws, 7777))
            .expect("nb ppc 4T");
        assert_eq!(
            ppc_1t, ppc_4t,
            "S5 1T == 4T posterior predictive bit-identity"
        );
        let pit_nb = loo_pit_discrete(
            fm_nb.response(),
            &ppc_1t,
            id_nb.log_likelihood.as_ref().expect("nb ll"),
            7778,
            0.05,
        )
        .expect("S5 nb loo_pit");
        assert_eq!(pit_nb.u_values.len(), n);
        assert!(pit_nb.ecdf_p_value.is_finite());
    }

    #[test]
    fn formula_model_indicator_interaction_and_lossless_i64() {
        let mut rng = SoRng::seed(2029);
        let n = 48;
        let treat: Vec<i64> = (0..n).map(|i| (i % 3) as i64).collect();
        let x: Vec<f64> = (0..n)
            .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let slope = match treat[i] {
                    1 => 1.5,
                    2 => -1.0,
                    _ => 0.0,
                };
                0.5 + slope * x[i] + 0.3 * rng.standard_normal()
            })
            .collect();

        let tbl = Table::from_columns([
            ("y", OwnedColumn::F64(y.clone())),
            ("treat", OwnedColumn::I64(treat.clone())),
            ("x", OwnedColumn::F64(x)),
        ])
        .expect("i() table");
        let fm = BayesFormulaModel::from_formula(
            "y ~ i(treat, x, ref=0)",
            &tbl.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect("BayesFormulaModel with i(treat, x, ref=0)");
        assert_eq!(fm.fixed_effect_names().len(), 3);
        let id = fm.sample_nuts(&fast_nuts_cfg(601)).expect("i() nuts");
        let sum = summarize(&id, 0.94).expect("i() summary");
        let b1 = sum.get("treat::1:x").expect("treat::1:x").mean;
        let b2 = sum.get("treat::2:x").expect("treat::2:x").mean;
        assert!((b1 - 1.5).abs() < 0.35, "b1={b1}");
        assert!((b2 - (-1.0)).abs() < 0.35, "b2={b2}");

        // Large exact i64 factor levels in `i(treat, ...)` remain lossless, while
        // lossy i64 (> 2^53) in the numeric interaction variable inside RE is refused.
        let big_treat: Vec<i64> = (0..n).map(|i| (1_i64 << 55) + (i % 2) as i64).collect();
        let group: Vec<i64> = (0..n).map(|i| (i % 4) as i64).collect();
        let lossy_x: Vec<i64> = (0..n).map(|i| (1_i64 << 54) + i as i64).collect();
        let tbl_lossy = Table::from_columns([
            ("y", OwnedColumn::F64(y)),
            ("treat", OwnedColumn::I64(big_treat)),
            ("x", OwnedColumn::I64(lossy_x)),
            ("g", OwnedColumn::I64(group)),
        ])
        .expect("lossy i() table");
        let err = BayesFormulaModel::from_formula(
            "y ~ (1 + i(treat, x) | g)",
            &tbl_lossy.as_view(),
            BayesFamily::Gaussian,
            &BayesFormulaConfig::default(),
        )
        .expect_err("lossy i64 interact_var inside RE i() must be rejected");
        assert!(matches!(err, SoError::InvalidInput(_)), "got {err:?}");
    }
}
