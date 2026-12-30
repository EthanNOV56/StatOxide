//! Exploratory Spatial Data Analysis (ESDA):
//!
//! - Global Moran's $I$ ([`moran_i`]), Bivariate Moran's $I_{xy}$ ([`bivariate_moran`]),
//!   Geary's $C$ ([`geary_c`]), Getis–Ord general $G$ ([`getis_ord_g`]), and binary
//!   Join Counts ([`join_counts`]) with exact analytical `Normality` / `Randomization`
//!   moments and deterministic Rayon permutation inference.
//! - Local Indicators of Spatial Association: Local Moran's $I_i$ ([`local_moran_lisa`])
//!   with HH/LH/LL/HL quadrants, L1-resident partial Fisher–Yates conditional permutations,
//!   and Benjamini–Hochberg FDR adjustment, plus local Getis–Ord $G_i / G_i^*$
//!   ([`getis_ord_gi_star`]).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{Alternative, ConfigBuilder, SoError, SoResult, SoRng, validate_finite_slice};

use crate::serde_util::{bh_fdr, normal_p_value, validate_alpha};
use crate::weights::SpatialWeights;

/// Analytical variance assumption for global and local spatial autocorrelation tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VarianceAssumption {
    /// Permutation / randomization variance (distribution-free conditional on observed values).
    #[default]
    Randomization,
    /// Gaussian i.i.d. normality assumption.
    Normality,
}

/// Sampling assumption for binary Join Count tests (`spdep::joincount.test`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinSampling {
    /// Free sampling (independent $\mathrm{Bernoulli}(p)$ trials).
    Free,
    /// Non-free sampling (hypergeometric fixed counts $(n_1, n_0)$).
    #[default]
    NonFree,
}

/// Local Moran (LISA) scatterplot quadrant classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LisaQuadrant {
    /// High value surrounded by high neighbors ($z_i \ge 0,\; (W z)_i \ge 0$).
    HH,
    /// Low value surrounded by high neighbors ($z_i < 0,\; (W z)_i \ge 0$).
    LH,
    /// Low value surrounded by low neighbors ($z_i < 0,\; (W z)_i < 0$).
    LL,
    /// High value surrounded by low neighbors ($z_i \ge 0,\; (W z)_i < 0$).
    HL,
    /// Observation with zero spatial neighbors (island).
    Island,
}

/// Configuration for global ESDA tests ([`moran_i`], [`bivariate_moran`], [`geary_c`], [`getis_ord_g`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EsdaConfig {
    /// Analytical variance assumption (`Randomization` or `Normality`).
    pub assumption: VarianceAssumption,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
    /// Number of Monte Carlo permutations (`0` disables permutation inference).
    pub permutations: usize,
    /// Deterministic 64-bit RNG seed for permutation inference.
    pub seed: u64,
}

impl Default for EsdaConfig {
    fn default() -> Self {
        Self {
            assumption: VarianceAssumption::Randomization,
            alternative: Alternative::TwoSided,
            permutations: 0,
            seed: 42,
        }
    }
}

impl EsdaConfig {
    /// Create a fluent [`EsdaConfigBuilder`].
    #[must_use]
    pub fn builder() -> EsdaConfigBuilder {
        EsdaConfigBuilder {
            config: Self::default(),
        }
    }
}

/// Fluent builder for [`EsdaConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EsdaConfigBuilder {
    config: EsdaConfig,
}

impl EsdaConfigBuilder {
    /// Set analytical variance assumption.
    #[must_use]
    pub const fn with_assumption(mut self, assumption: VarianceAssumption) -> Self {
        self.config.assumption = assumption;
        self
    }

    /// Set alternative hypothesis direction.
    #[must_use]
    pub const fn with_alternative(mut self, alternative: Alternative) -> Self {
        self.config.alternative = alternative;
        self
    }

    /// Set number of Monte Carlo permutations (`0` disables permutation testing).
    #[must_use]
    pub const fn with_permutations(mut self, permutations: usize) -> Self {
        self.config.permutations = permutations;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }
}

impl ConfigBuilder for EsdaConfigBuilder {
    type Config = EsdaConfig;

    fn build(self) -> SoResult<Self::Config> {
        Ok(self.config)
    }
}

/// Result of global Moran's $I$ or Bivariate Moran's $I_{xy}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoranResult {
    /// Observed Moran statistic ($I$ or $I_{xy}$).
    pub statistic: f64,
    /// Analytical expectation under the null.
    pub expected: f64,
    /// Analytical variance under [`VarianceAssumption`].
    pub variance: f64,
    /// Standardized analytical $z$-score.
    pub z_score: f64,
    /// Analytical normal p-value under `alternative`.
    pub p_value: f64,
    /// Optional permutation pseudo p-value `(count + 1) / (R + 1)`.
    pub p_perm: Option<f64>,
    /// Optional standardized permutation $z$-score.
    pub z_perm: Option<f64>,
    /// Number of permutations performed (`0` if disabled).
    pub permutations: usize,
    /// Analytical variance assumption used.
    pub assumption: VarianceAssumption,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
}

/// Configuration for Local Moran's $I_i$ ([`local_moran_lisa`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LisaConfig {
    /// Analytical variance assumption (used when `conditional == false`).
    pub assumption: VarianceAssumption,
    /// Use Sokal–Oden–Thomson (1998) conditional moments (`spdep::localmoran` default: `true`).
    pub conditional: bool,
    /// Use ML denominator $s^2 = m_2 = \frac{1}{n}\sum z_k^2$ (`true`, `spdep` default)
    /// vs unbiased $\frac{1}{n-1}\sum z_k^2$ (`false`, `esda` default).
    pub mlvar: bool,
    /// Number of conditional permutations per site (`0` disables permutations; default `999`).
    pub permutations: usize,
    /// Deterministic 64-bit RNG seed.
    pub seed: u64,
    /// Significance threshold $\alpha \in (0, 1)$ for FDR significance flags.
    pub alpha: f64,
}

impl Default for LisaConfig {
    fn default() -> Self {
        Self {
            assumption: VarianceAssumption::Randomization,
            conditional: true,
            mlvar: true,
            permutations: 999,
            seed: 42,
            alpha: 0.05,
        }
    }
}

impl LisaConfig {
    /// Create a fluent [`LisaConfigBuilder`].
    #[must_use]
    pub fn builder() -> LisaConfigBuilder {
        LisaConfigBuilder {
            config: Self::default(),
        }
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `alpha` is invalid.
    pub fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)
    }
}

/// Fluent builder for [`LisaConfig`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LisaConfigBuilder {
    config: LisaConfig,
}

impl LisaConfigBuilder {
    /// Set analytical variance assumption.
    #[must_use]
    pub const fn with_assumption(mut self, assumption: VarianceAssumption) -> Self {
        self.config.assumption = assumption;
        self
    }

    /// Set whether to use conditional moments (`spdep` default `true`).
    #[must_use]
    pub const fn with_conditional(mut self, conditional: bool) -> Self {
        self.config.conditional = conditional;
        self
    }

    /// Set variance scaling (`true` for $1/n$, `false` for $1/(n-1)$).
    #[must_use]
    pub const fn with_mlvar(mut self, mlvar: bool) -> Self {
        self.config.mlvar = mlvar;
        self
    }

    /// Set number of conditional permutations per site.
    #[must_use]
    pub const fn with_permutations(mut self, permutations: usize) -> Self {
        self.config.permutations = permutations;
        self
    }

    /// Set deterministic RNG seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.config.seed = seed;
        self
    }

    /// Set FDR significance threshold $\alpha \in (0, 1)$.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f64) -> Self {
        self.config.alpha = alpha;
        self
    }
}

impl ConfigBuilder for LisaConfigBuilder {
    type Config = LisaConfig;

    fn build(self) -> SoResult<Self::Config> {
        self.config.validate()?;
        Ok(self.config)
    }
}

/// Result of Local Moran's $I_i$ (LISA).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LisaResult {
    /// Local Moran statistic $I_i$ for each observation.
    pub local_i: Vec<f64>,
    /// Analytical expectation $\mathbb{E}\[I_i\]$ (conditional or unconditional).
    pub expected: Vec<f64>,
    /// Analytical variance $\operatorname{Var}(I_i)$.
    pub variance: Vec<f64>,
    /// Analytical standardized $z$-scores.
    pub z_scores: Vec<f64>,
    /// Analytical two-sided normal p-values.
    pub p_values: Vec<f64>,
    /// Optional two-sided conditional permutation pseudo p-values.
    pub p_perm: Option<Vec<f64>>,
    /// Benjamini–Hochberg FDR $q$-values (applied to `p_perm` if present, else `p_values`).
    pub p_fdr: Vec<f64>,
    /// Quadrant classification (`HH`, `LH`, `LL`, `HL`, or `Island`).
    pub quadrants: Vec<LisaQuadrant>,
    /// Local FDR significance flags (`p_fdr[i] < alpha` and non-island).
    pub significant_fdr: Vec<bool>,
    /// Number of conditional permutations executed per site.
    pub permutations: usize,
    /// Significance threshold $\alpha$.
    pub alpha: f64,
}

/// Result of global Geary's $C$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GearyResult {
    /// Observed Geary's $C$ statistic ($C < 1$ indicates positive spatial autocorrelation).
    pub statistic: f64,
    /// Analytical expectation (`1.0`).
    pub expected: f64,
    /// Analytical variance under [`VarianceAssumption`].
    pub variance: f64,
    /// Standardized analytical $z$-score $(C - 1) / \sqrt{\operatorname{Var}(C)}$.
    pub z_score: f64,
    /// Analytical normal p-value under `alternative`.
    pub p_value: f64,
    /// Optional permutation pseudo p-value.
    pub p_perm: Option<f64>,
    /// Optional permutation $z$-score.
    pub z_perm: Option<f64>,
    /// Number of permutations performed.
    pub permutations: usize,
    /// Analytical variance assumption used.
    pub assumption: VarianceAssumption,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
}

/// Result of global Getis–Ord $G$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GetisOrdGResult {
    /// Observed Getis–Ord general $G$ statistic.
    pub statistic: f64,
    /// Analytical expectation $S_0 / (n(n - 1))$.
    pub expected: f64,
    /// Analytical randomization variance.
    pub variance: f64,
    /// Standardized analytical $z$-score.
    pub z_score: f64,
    /// Analytical normal p-value under `alternative`.
    pub p_value: f64,
    /// Optional permutation pseudo p-value.
    pub p_perm: Option<f64>,
    /// Optional permutation $z$-score.
    pub z_perm: Option<f64>,
    /// Number of permutations performed.
    pub permutations: usize,
    /// Alternative hypothesis direction.
    pub alternative: Alternative,
}

/// Result of local Getis–Ord $G_i$ or $G_i^*$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GetisOrdLocalResult {
    /// Local $G_i$ or $G_i^*$ standardized $z$-scores.
    pub z_scores: Vec<f64>,
    /// Two-sided analytical normal p-values.
    pub p_values: Vec<f64>,
    /// Optional two-sided conditional permutation pseudo p-values.
    pub p_perm: Option<Vec<f64>>,
    /// Benjamini–Hochberg FDR $q$-values.
    pub p_fdr: Vec<f64>,
    /// Whether self-weights were included ($G_i^*$ when `true`, $G_i$ when `false`).
    pub star: bool,
    /// Number of permutations executed.
    pub permutations: usize,
}

/// Single join-count statistic (`BB`, `WW`, or `BW`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JoinCountStat {
    /// Observed join count.
    pub observed: f64,
    /// Analytical expectation under `sampling`.
    pub expected: f64,
    /// Analytical variance under `sampling`.
    pub variance: f64,
    /// Standardized analytical $z$-score.
    pub z_score: f64,
    /// Two-sided analytical normal p-value.
    pub p_value: f64,
    /// Optional two-sided permutation pseudo p-value.
    pub p_perm: Option<f64>,
}

/// Result of binary Join Count analysis (`BB`, `WW`, `BW`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JoinCountsResult {
    /// Black–Black (`1-1`) join count test.
    pub bb: JoinCountStat,
    /// White–White (`0-0`) join count test.
    pub ww: JoinCountStat,
    /// Black–White (`1-0` / `0-1`) join count test.
    pub bw: JoinCountStat,
    /// Count of `true` (`1`) observations $n_1$.
    pub n_black: usize,
    /// Count of `false` (`0`) observations $n_0$.
    pub n_white: usize,
    /// Sampling assumption (`Free` or `NonFree`).
    pub sampling: JoinSampling,
    /// Number of permutations executed.
    pub permutations: usize,
}

// ---------------------------------------------------------------------------
// 1. Global Moran's I
// ---------------------------------------------------------------------------

/// Compute Global Moran's $I$ with exact analytical `Normality` / `Randomization` moments
/// and optional deterministic Rayon permutation inference.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] if inputs are invalid or constant.
pub fn moran_i(x: &[f64], weights: &SpatialWeights, config: &EsdaConfig) -> SoResult<MoranResult> {
    let n = validate_esda_inputs("moran_i", x, weights, 4)?;
    let (z, m2, b2) = centered_moments(x, "moran_i")?;
    let s0 = weights.s0();
    let s1 = weights.s1();
    let s2 = weights.s2();
    let n_f = n as f64;
    let denom_z2 = n_f * m2;

    let wz = weights.lag(&z)?;
    let quad: f64 = z.iter().zip(wz.iter()).map(|(&zi, &wzi)| zi * wzi).sum();
    let stat = (n_f / s0) * (quad / denom_z2);
    let expected = -1.0 / (n_f - 1.0);

    let variance = match config.assumption {
        VarianceAssumption::Normality => {
            let num = n_f * n_f * s1 - n_f * s2 + 3.0 * s0 * s0;
            let den = s0 * s0 * (n_f * n_f - 1.0);
            (num / den - expected * expected).max(0.0)
        }
        VarianceAssumption::Randomization => {
            let t1 = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0 * s0);
            let t2 = b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0 * s0);
            let den = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0 * s0;
            ((t1 - t2) / den - expected * expected).max(0.0)
        }
    };

    let z_score = standardized_z(stat, expected, variance);
    let p_value = normal_p_value(z_score, config.alternative);

    let (p_perm, z_perm) = if config.permutations > 0 {
        let scale = n_f / (s0 * denom_z2);
        let sims: Vec<f64> = (0..config.permutations)
            .into_par_iter()
            .map(|r| {
                let mut rng = SoRng::replicate_stream(config.seed, 0x4D4F_5241_4E01, r as u64);
                let mut zp = z.clone();
                rng.shuffle(&mut zp);
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let (cols, vals) = weights.row_entries(i);
                    let mut lag = 0.0_f64;
                    for (&j, &wij) in cols.iter().zip(vals.iter()) {
                        lag += wij * zp[j];
                    }
                    acc += zp[i] * lag;
                }
                scale * acc
            })
            .collect();
        let (pp, zp) = summarize_permutations(stat, &sims, config.alternative);
        (Some(pp), Some(zp))
    } else {
        (None, None)
    };

    Ok(MoranResult {
        statistic: stat,
        expected,
        variance,
        z_score,
        p_value,
        p_perm,
        z_perm,
        permutations: config.permutations,
        assumption: config.assumption,
        alternative: config.alternative,
    })
}

// ---------------------------------------------------------------------------
// 2. Bivariate Global Moran's I_xy
// ---------------------------------------------------------------------------

/// Compute Bivariate Global Moran's $I_{xy} = \frac{n}{S_0} \tilde{u}^\top W \tilde{v}$
/// (`esda.Moran_BV` parity) with exact analytical moments and optional permutation inference.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] on invalid or constant inputs.
pub fn bivariate_moran(
    x: &[f64],
    y: &[f64],
    weights: &SpatialWeights,
    config: &EsdaConfig,
) -> SoResult<MoranResult> {
    let n = validate_esda_inputs("bivariate_moran", x, weights, 4)?;
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "bivariate_moran y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    validate_finite_slice("y", y)?;

    let (zx, m2x, _) = centered_moments(x, "bivariate_moran x")?;
    let (zy, m2y, _) = centered_moments(y, "bivariate_moran y")?;
    let n_f = n as f64;
    let norm_x = (n_f * m2x).sqrt();
    let norm_y = (n_f * m2y).sqrt();
    let u: Vec<f64> = zx.iter().map(|&v| v / norm_x).collect();
    let v: Vec<f64> = zy.iter().map(|&val| val / norm_y).collect();

    let s0 = weights.s0();
    let wv = weights.lag(&v)?;
    let stat = (n_f / s0)
        * u.iter()
            .zip(wv.iter())
            .map(|(&ui, &wvi)| ui * wvi)
            .sum::<f64>();
    let expected = 0.0_f64;

    let variance = match config.assumption {
        VarianceAssumption::Randomization => {
            // Permute y holding x fixed: a = W^T u, Var_R = (n/S0)^2 * sum (a_i - a_bar)^2 / (n - 1).
            let a = weights.lag_transpose(&u)?;
            let a_mean = a.iter().sum::<f64>() / n_f;
            let ss_a: f64 = a.iter().map(|&ai| (ai - a_mean) * (ai - a_mean)).sum();
            let scale = n_f / s0;
            (scale * scale * ss_a / (n_f - 1.0)).max(0.0)
        }
        VarianceAssumption::Normality => {
            let sum_w2 = weights.trace_wtw();
            let sum_r2: f64 = weights.row_sums().iter().map(|&r| r * r).sum();
            let sum_c2: f64 = weights.col_sums().iter().map(|&c| c * c).sum();
            let num = n_f * n_f * sum_w2 - n_f * (sum_r2 + sum_c2) + s0 * s0;
            let den = (n_f - 1.0) * (n_f - 1.0) * s0 * s0;
            (num / den).max(0.0)
        }
    };

    let z_score = standardized_z(stat, expected, variance);
    let p_value = normal_p_value(z_score, config.alternative);

    let (p_perm, z_perm) = if config.permutations > 0 {
        // Permuting v holding a = W^T u fixed: u^T W v_perm = a^T v_perm (O(n) per replicate!).
        let a = weights.lag_transpose(&u)?;
        let scale = n_f / s0;
        let sims: Vec<f64> = (0..config.permutations)
            .into_par_iter()
            .map(|r| {
                let mut rng = SoRng::replicate_stream(config.seed, 0x4256_4D4F_5201, r as u64);
                let mut vp = v.clone();
                rng.shuffle(&mut vp);
                let dot_av: f64 = a.iter().zip(vp.iter()).map(|(&ai, &vi)| ai * vi).sum();
                scale * dot_av
            })
            .collect();
        let (pp, zp) = summarize_permutations(stat, &sims, config.alternative);
        (Some(pp), Some(zp))
    } else {
        (None, None)
    };

    Ok(MoranResult {
        statistic: stat,
        expected,
        variance,
        z_score,
        p_value,
        p_perm,
        z_perm,
        permutations: config.permutations,
        assumption: config.assumption,
        alternative: config.alternative,
    })
}

// ---------------------------------------------------------------------------
// 3. Global Geary's C
// ---------------------------------------------------------------------------

/// Compute Global Geary's $C$ with exact analytical `Normality` / `Randomization` moments
/// and optional deterministic Rayon permutation inference.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] on invalid or constant inputs.
pub fn geary_c(x: &[f64], weights: &SpatialWeights, config: &EsdaConfig) -> SoResult<GearyResult> {
    let n = validate_esda_inputs("geary_c", x, weights, 4)?;
    let (z, m2, b2) = centered_moments(x, "geary_c")?;
    let s0 = weights.s0();
    let s1 = weights.s1();
    let s2 = weights.s2();
    let n_f = n as f64;
    let denom_z2 = n_f * m2;

    let mut diff_sq_sum = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let (cols, vals) = weights.row_entries(i);
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            let d = xi - x[j];
            diff_sq_sum += wij * d * d;
        }
    }
    let stat = ((n_f - 1.0) / (2.0 * s0)) * (diff_sq_sum / denom_z2);
    let expected = 1.0_f64;

    let variance = match config.assumption {
        VarianceAssumption::Normality => {
            let num = (2.0 * s1 + s2) * (n_f - 1.0) - 4.0 * s0 * s0;
            let den = 2.0 * (n_f + 1.0) * s0 * s0;
            (num / den).max(0.0)
        }
        VarianceAssumption::Randomization => {
            let t1 = (n_f - 1.0) * s1 * (n_f * n_f - 3.0 * n_f + 3.0 - (n_f - 1.0) * b2);
            let t2 = 0.25
                * (n_f - 1.0)
                * s2
                * (n_f * n_f + 3.0 * n_f - 6.0 - (n_f * n_f - n_f + 2.0) * b2);
            let t3 = s0 * s0 * (n_f * n_f - 3.0 - (n_f - 1.0) * (n_f - 1.0) * b2);
            let den = n_f * (n_f - 2.0) * (n_f - 3.0) * s0 * s0;
            ((t1 - t2 + t3) / den).max(0.0)
        }
    };

    let z_score = standardized_z(stat, expected, variance);
    let p_value = normal_p_value(z_score, config.alternative);

    let (p_perm, z_perm) = if config.permutations > 0 {
        let scale = (n_f - 1.0) / (2.0 * s0 * denom_z2);
        let sims: Vec<f64> = (0..config.permutations)
            .into_par_iter()
            .map(|r| {
                let mut rng = SoRng::replicate_stream(config.seed, 0x4745_4152_5901, r as u64);
                let mut zp = z.clone();
                rng.shuffle(&mut zp);
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let zi = zp[i];
                    let (cols, vals) = weights.row_entries(i);
                    for (&j, &wij) in cols.iter().zip(vals.iter()) {
                        let d = zi - zp[j];
                        acc += wij * d * d;
                    }
                }
                scale * acc
            })
            .collect();
        let (pp, zp) = summarize_permutations(stat, &sims, config.alternative);
        (Some(pp), Some(zp))
    } else {
        (None, None)
    };

    Ok(GearyResult {
        statistic: stat,
        expected,
        variance,
        z_score,
        p_value,
        p_perm,
        z_perm,
        permutations: config.permutations,
        assumption: config.assumption,
        alternative: config.alternative,
    })
}

// ---------------------------------------------------------------------------
// 4. Global Getis-Ord G
// ---------------------------------------------------------------------------

/// Compute Global Getis–Ord general $G$ statistic ($x_i \ge 0$) with exact randomization
/// moments and optional permutation inference.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if any $x_i < 0$ or $(\sum x_i)^2 - \sum x_i^2 \le 0$.
pub fn getis_ord_g(
    x: &[f64],
    weights: &SpatialWeights,
    config: &EsdaConfig,
) -> SoResult<GetisOrdGResult> {
    let n = validate_esda_inputs("getis_ord_g", x, weights, 4)?;
    for (idx, &xi) in x.iter().enumerate() {
        if xi < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "getis_ord_g requires non-negative x, got x[{idx}]={xi}"
            )));
        }
    }

    let mut s1_pow = 0.0_f64;
    let mut s2_pow = 0.0_f64;
    let mut s3_pow = 0.0_f64;
    let mut s4_pow = 0.0_f64;
    for &xi in x {
        let x2 = xi * xi;
        s1_pow += xi;
        s2_pow += x2;
        s3_pow += x2 * xi;
        s4_pow += x2 * x2;
    }
    let denom_x = s1_pow * s1_pow - s2_pow;
    if denom_x <= 0.0 || !denom_x.is_finite() {
        return Err(SoError::InvalidInput(
            "getis_ord_g requires (sum x)^2 - sum(x^2) > 0".to_owned(),
        ));
    }

    let mut num = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let (cols, vals) = weights.row_entries(i);
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            if j != i {
                num += wij * xi * x[j];
            }
        }
    }
    let stat = num / denom_x;

    let n_f = n as f64;
    let s0 = weights.s0();
    let s1 = weights.s1();
    let s2 = weights.s2();
    let expected = s0 / (n_f * (n_f - 1.0));

    let b0 = (n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0 * s0;
    let b1 = -((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0 * s0);
    let b2 = -(2.0 * n_f * s1 - (n_f + 3.0) * s2 + 6.0 * s0 * s0);
    let b3 = 4.0 * (n_f - 1.0) * s1 - 2.0 * (n_f + 1.0) * s2 + 8.0 * s0 * s0;
    let b4 = s1 - s2 + s0 * s0;

    let var_num = b0 * s2_pow * s2_pow
        + b1 * s4_pow
        + b2 * s1_pow * s1_pow * s2_pow
        + b3 * s1_pow * s3_pow
        + b4 * s1_pow.powi(4);
    let var_den = denom_x * denom_x * n_f * (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0);
    let variance = (var_num / var_den - expected * expected).max(0.0);

    let z_score = standardized_z(stat, expected, variance);
    let p_value = normal_p_value(z_score, config.alternative);

    let (p_perm, z_perm) = if config.permutations > 0 {
        let inv_denom = 1.0 / denom_x;
        let sims: Vec<f64> = (0..config.permutations)
            .into_par_iter()
            .map(|r| {
                let mut rng = SoRng::replicate_stream(config.seed, 0x4745_5449_5301, r as u64);
                let mut xp = x.to_vec();
                rng.shuffle(&mut xp);
                let mut acc = 0.0_f64;
                for i in 0..n {
                    let xi = xp[i];
                    let (cols, vals) = weights.row_entries(i);
                    for (&j, &wij) in cols.iter().zip(vals.iter()) {
                        if j != i {
                            acc += wij * xi * xp[j];
                        }
                    }
                }
                acc * inv_denom
            })
            .collect();
        let (pp, zp) = summarize_permutations(stat, &sims, config.alternative);
        (Some(pp), Some(zp))
    } else {
        (None, None)
    };

    Ok(GetisOrdGResult {
        statistic: stat,
        expected,
        variance,
        z_score,
        p_value,
        p_perm,
        z_perm,
        permutations: config.permutations,
        alternative: config.alternative,
    })
}

// ---------------------------------------------------------------------------
// 5. Local Moran's I_i (LISA) with L1-resident partial Fisher-Yates permutations
// ---------------------------------------------------------------------------

/// Compute Local Moran's $I_i$ (LISA) with exact analytical moments (`conditional` or
/// unconditional), HH/LH/LL/HL quadrant labels, L1-resident partial Fisher–Yates conditional
/// permutations, and Benjamini–Hochberg FDR $q$-values.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] if inputs or config are invalid.
pub fn local_moran_lisa(
    x: &[f64],
    weights: &SpatialWeights,
    config: &LisaConfig,
) -> SoResult<LisaResult> {
    config.validate()?;
    let n = validate_esda_inputs("local_moran_lisa", x, weights, 4)?;
    if n > u32::MAX as usize {
        return Err(SoError::InvalidInput(format!(
            "local_moran_lisa requires n <= {}, got {n}",
            u32::MAX
        )));
    }
    let (z, m2, b2) = centered_moments(x, "local_moran_lisa")?;
    let n_f = n as f64;
    let s2_var = if config.mlvar {
        m2
    } else {
        m2 * n_f / (n_f - 1.0)
    };
    let gamma = m2 / s2_var;
    let inv_s2 = 1.0 / s2_var;

    let mut local_i = vec![0.0_f64; n];
    let mut expected = vec![0.0_f64; n];
    let mut variance = vec![0.0_f64; n];
    let mut z_scores = vec![0.0_f64; n];
    let mut p_values = vec![1.0_f64; n];
    let mut quadrants = vec![LisaQuadrant::Island; n];

    for i in 0..n {
        let (cols, vals) = weights.row_entries(i);
        let mut wi_sum = 0.0_f64;
        let mut wi_sq_sum = 0.0_f64;
        let mut lag = 0.0_f64;
        let mut deg = 0usize;
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            if j == i {
                continue;
            }
            wi_sum += wij;
            wi_sq_sum += wij * wij;
            lag += wij * z[j];
            deg += 1;
        }
        if deg == 0 {
            continue;
        }

        let zi = z[i];
        let li = zi * inv_s2 * lag;
        local_i[i] = li;
        quadrants[i] = match (zi >= 0.0, lag >= 0.0) {
            (true, true) => LisaQuadrant::HH,
            (false, true) => LisaQuadrant::LH,
            (false, false) => LisaQuadrant::LL,
            (true, false) => LisaQuadrant::HL,
        };

        let (ei, vi) = if config.conditional {
            let e_c = -gamma * (zi * zi / ((n_f - 1.0) * m2)) * wi_sum;
            let scale = gamma * (zi / m2);
            let w_term = wi_sq_sum - (wi_sum * wi_sum) / (n_f - 1.0);
            let m_term = m2 - (zi * zi) / (n_f - 1.0);
            let v_c = (scale * scale * (n_f / (n_f - 2.0)) * w_term * m_term).max(0.0);
            (e_c, v_c)
        } else {
            let e_u = -gamma * wi_sum / (n_f - 1.0);
            let base = wi_sum / (n_f - 1.0);
            let v_u = match config.assumption {
                VarianceAssumption::Randomization => {
                    let t1 = wi_sq_sum * (n_f - b2) / (n_f - 1.0);
                    let t2 = (wi_sum * wi_sum - wi_sq_sum) * (2.0 * b2 - n_f)
                        / ((n_f - 1.0) * (n_f - 2.0));
                    (gamma * gamma * (t1 + t2 - base * base)).max(0.0)
                }
                VarianceAssumption::Normality => {
                    let t1 = n_f * wi_sq_sum / (n_f + 1.0);
                    let t2 = (n_f - 3.0) * wi_sum * wi_sum / ((n_f - 1.0) * (n_f + 1.0));
                    (gamma * gamma * (t1 - t2 - base * base)).max(0.0)
                }
            };
            (e_u, v_u)
        };

        expected[i] = ei;
        variance[i] = vi;
        let zs = standardized_z(li, ei, vi);
        z_scores[i] = zs;
        p_values[i] = normal_p_value(zs, Alternative::TwoSided);
    }

    let p_perm = if config.permutations > 0 {
        let r_perms = config.permutations;
        let base_rng = SoRng::seed(config.seed);

        struct LisaScratch {
            pool: Vec<u32>,
            inv_pos: Vec<u32>,
        }
        let init_scratch = || {
            let pool: Vec<u32> = (0..n).map(|idx| idx as u32).collect();
            let inv_pos = pool.clone();
            LisaScratch { pool, inv_pos }
        };

        let p_vec: Vec<f64> = (0..n)
            .into_par_iter()
            .map_init(init_scratch, |sc, i| {
                let (cols, vals) = weights.row_entries(i);
                let mut w_no_self: Vec<f64> = Vec::with_capacity(cols.len());
                for (&j, &wij) in cols.iter().zip(vals.iter()) {
                    if j != i {
                        w_no_self.push(wij);
                    }
                }
                let deg = w_no_self.len();
                if deg == 0 {
                    return 1.0;
                }

                // Move focal site `i` to pool[n - 1] in O(1).
                let pos_i = sc.inv_pos[i] as usize;
                let last_val = sc.pool[n - 1] as usize;
                sc.pool.swap(pos_i, n - 1);
                sc.inv_pos[i] = (n - 1) as u32;
                sc.inv_pos[last_val] = pos_i as u32;

                let mut rng = base_rng.split_stream(i as u64);
                let z_i_over_s2 = z[i] * inv_s2;
                let obs_i = local_i[i];
                let mut c_ge = 0usize;
                let mut c_le = 0usize;
                let n_rem = n - 1;

                for _ in 0..r_perms {
                    let mut lag_sim = 0.0_f64;
                    for (step, &wij) in w_no_self.iter().enumerate() {
                        let span = n_rem - step;
                        let offset = rng.gen_range_usize(span).unwrap_or(0);
                        let pick = step + offset;
                        let val_step = sc.pool[step] as usize;
                        let val_pick = sc.pool[pick] as usize;
                        sc.pool.swap(step, pick);
                        sc.inv_pos[val_step] = pick as u32;
                        sc.inv_pos[val_pick] = step as u32;
                        lag_sim += wij * z[val_pick];
                    }
                    let i_sim = z_i_over_s2 * lag_sim;
                    if i_sim >= obs_i {
                        c_ge += 1;
                    }
                    if i_sim <= obs_i {
                        c_le += 1;
                    }
                }
                let p_sim = ((c_ge.min(c_le) + 1) as f64) / ((r_perms + 1) as f64);
                (2.0 * p_sim).min(1.0)
            })
            .collect();
        Some(p_vec)
    } else {
        None
    };

    let p_fdr = match &p_perm {
        Some(pp) => bh_fdr(pp),
        None => bh_fdr(&p_values),
    };
    let significant_fdr: Vec<bool> = (0..n)
        .map(|i| quadrants[i] != LisaQuadrant::Island && p_fdr[i] < config.alpha)
        .collect();

    Ok(LisaResult {
        local_i,
        expected,
        variance,
        z_scores,
        p_values,
        p_perm,
        p_fdr,
        quadrants,
        significant_fdr,
        permutations: config.permutations,
        alpha: config.alpha,
    })
}

// ---------------------------------------------------------------------------
// 6. Local Getis-Ord G_i and G_i*
// ---------------------------------------------------------------------------

/// Compute local Getis–Ord $G_i$ (`star = false`) or $G_i^*$ (`star = true`, Ord & Getis 1995).
///
/// When `star == true`, any site whose weight matrix lacks a nonzero diagonal entry uses
/// `self_weight` as its self-weight $\tilde{w}_{ii}$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] on invalid inputs.
pub fn getis_ord_gi_star(
    x: &[f64],
    weights: &SpatialWeights,
    star: bool,
    self_weight: f64,
    permutations: usize,
    seed: u64,
) -> SoResult<GetisOrdLocalResult> {
    let n = validate_esda_inputs("getis_ord_gi_star", x, weights, 4)?;
    if !self_weight.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "self_weight".to_owned(),
            index: 0,
        });
    }
    if star && self_weight < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "getis_ord_gi_star requires self_weight >= 0.0, got {self_weight}"
        )));
    }
    if n > u32::MAX as usize {
        return Err(SoError::InvalidInput(format!(
            "getis_ord_gi_star requires n <= {}, got {n}",
            u32::MAX
        )));
    }

    let n_f = n as f64;
    let x_mean = x.iter().sum::<f64>() / n_f;
    let z: Vec<f64> = x.iter().map(|&xi| xi - x_mean).collect();
    let ss_total: f64 = z.iter().map(|&zi| zi * zi).sum();
    if ss_total <= 0.0 {
        return Err(SoError::InvalidInput(
            "getis_ord_gi_star requires non-constant x".to_owned(),
        ));
    }
    let s_global = (ss_total / n_f).sqrt();

    let mut z_scores = vec![0.0_f64; n];
    let mut p_values = vec![1.0_f64; n];

    for i in 0..n {
        let (cols, vals) = weights.row_entries(i);
        if star {
            let mut w_sum = 0.0_f64;
            let mut w_sq_sum = 0.0_f64;
            let mut wx = 0.0_f64;
            let mut saw_self = false;
            for (&j, &wij) in cols.iter().zip(vals.iter()) {
                if j == i {
                    saw_self = true;
                    let wii = if wij != 0.0 { wij } else { self_weight };
                    w_sum += wii;
                    w_sq_sum += wii * wii;
                    wx += wii * x[i];
                } else {
                    w_sum += wij;
                    w_sq_sum += wij * wij;
                    wx += wij * x[j];
                }
            }
            if !saw_self && self_weight != 0.0 {
                w_sum += self_weight;
                w_sq_sum += self_weight * self_weight;
                wx += self_weight * x[i];
            }
            let rad = (n_f * w_sq_sum - w_sum * w_sum) / (n_f - 1.0);
            let denom = s_global * rad.max(0.0).sqrt();
            if denom > 0.0 {
                let gi = (wx - x_mean * w_sum) / denom;
                z_scores[i] = gi;
                p_values[i] = normal_p_value(gi, Alternative::TwoSided);
            }
        } else {
            let mut w_sum = 0.0_f64;
            let mut w_sq_sum = 0.0_f64;
            let mut wx = 0.0_f64;
            for (&j, &wij) in cols.iter().zip(vals.iter()) {
                if j != i {
                    w_sum += wij;
                    w_sq_sum += wij * wij;
                    wx += wij * x[j];
                }
            }
            let x_mean_loo = x_mean - z[i] / (n_f - 1.0);
            let ss_loo = (ss_total - (n_f / (n_f - 1.0)) * z[i] * z[i]).max(0.0);
            let s_loo = (ss_loo / (n_f - 1.0)).sqrt();
            let rad = ((n_f - 1.0) * w_sq_sum - w_sum * w_sum) / (n_f - 2.0);
            let denom = s_loo * rad.max(0.0).sqrt();
            if denom > 0.0 {
                let gi = (wx - x_mean_loo * w_sum) / denom;
                z_scores[i] = gi;
                p_values[i] = normal_p_value(gi, Alternative::TwoSided);
            }
        }
    }

    let p_perm = if permutations > 0 {
        let base_rng = SoRng::seed(seed);
        struct GiScratch {
            pool: Vec<u32>,
            inv_pos: Vec<u32>,
        }
        let init_scratch = || {
            let pool: Vec<u32> = (0..n).map(|idx| idx as u32).collect();
            let inv_pos = pool.clone();
            GiScratch { pool, inv_pos }
        };

        let p_vec: Vec<f64> = (0..n)
            .into_par_iter()
            .map_init(init_scratch, |sc, i| {
                let (cols, vals) = weights.row_entries(i);
                let mut w_no_self: Vec<f64> = Vec::with_capacity(cols.len());
                let mut w_self = 0.0_f64;
                let mut saw_self = false;
                for (&j, &wij) in cols.iter().zip(vals.iter()) {
                    if j == i {
                        saw_self = true;
                        w_self = if wij != 0.0 { wij } else { self_weight };
                    } else {
                        w_no_self.push(wij);
                    }
                }
                if star && !saw_self {
                    w_self = self_weight;
                }
                let deg = w_no_self.len();
                if deg == 0 {
                    return 1.0;
                }

                // Compute observed wx (monotone linear function of G_i / G_i*).
                let mut obs_wx = if star { w_self * x[i] } else { 0.0 };
                for (&j, &wij) in cols.iter().zip(vals.iter()) {
                    if j != i {
                        obs_wx += wij * x[j];
                    }
                }

                let pos_i = sc.inv_pos[i] as usize;
                let last_val = sc.pool[n - 1] as usize;
                sc.pool.swap(pos_i, n - 1);
                sc.inv_pos[i] = (n - 1) as u32;
                sc.inv_pos[last_val] = pos_i as u32;

                let mut rng = base_rng.split_stream(i as u64 ^ 0x6769_7374_6172);
                let mut c_ge = 0usize;
                let mut c_le = 0usize;
                let n_rem = n - 1;
                for _ in 0..permutations {
                    let mut sim_wx = if star { w_self * x[i] } else { 0.0 };
                    for (step, &wij) in w_no_self.iter().enumerate() {
                        let offset = rng.gen_range_usize(n_rem - step).unwrap_or(0);
                        let pick = step + offset;
                        let val_step = sc.pool[step] as usize;
                        let val_pick = sc.pool[pick] as usize;
                        sc.pool.swap(step, pick);
                        sc.inv_pos[val_step] = pick as u32;
                        sc.inv_pos[val_pick] = step as u32;
                        sim_wx += wij * x[val_pick];
                    }
                    if sim_wx >= obs_wx {
                        c_ge += 1;
                    }
                    if sim_wx <= obs_wx {
                        c_le += 1;
                    }
                }
                let p_sim = ((c_ge.min(c_le) + 1) as f64) / ((permutations + 1) as f64);
                (2.0 * p_sim).min(1.0)
            })
            .collect();
        Some(p_vec)
    } else {
        None
    };

    let p_fdr = match &p_perm {
        Some(pp) => bh_fdr(pp),
        None => bh_fdr(&p_values),
    };

    Ok(GetisOrdLocalResult {
        z_scores,
        p_values,
        p_perm,
        p_fdr,
        star,
        permutations,
    })
}

// ---------------------------------------------------------------------------
// 7. Join Counts (Free & NonFree, exact moments + permutation)
// ---------------------------------------------------------------------------

/// Compute binary Join Count tests (`BB`, `WW`, `BW`) under [`JoinSampling::Free`] or
/// [`JoinSampling::NonFree`] with optional Rayon permutation inference.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`], or
/// [`SoError::InvalidInput`] on invalid dimensions, `p_black` outside `(0, 1)`, or zero $S_0$.
pub fn join_counts(
    x: &[bool],
    weights: &SpatialWeights,
    sampling: JoinSampling,
    p_black: Option<f64>,
    permutations: usize,
    seed: u64,
) -> SoResult<JoinCountsResult> {
    let n = weights.n();
    if x.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "join_counts input".to_owned(),
            expected: n,
            actual: x.len(),
        });
    }
    if n < 4 {
        return Err(SoError::InsufficientObservations {
            context: "join_counts".to_owned(),
            required: 4,
            actual: n,
        });
    }
    if weights.s0() <= 0.0 {
        return Err(SoError::InvalidInput(
            "join_counts requires weights with S0 > 0".to_owned(),
        ));
    }

    let n1 = x.iter().filter(|&&b| b).count();
    let n0 = n - n1;
    let n_f = n as f64;
    let n1_f = n1 as f64;
    let n0_f = n0 as f64;

    let (bb_obs, ww_obs, bw_obs) = eval_join_counts(x, weights);
    let s0 = weights.s0();
    let s1 = weights.s1();
    let s2 = weights.s2();

    let (e_bb, v_bb, e_ww, v_ww, e_bw, v_bw) = match sampling {
        JoinSampling::Free => {
            let p = match p_black {
                Some(pv) => {
                    if !pv.is_finite() || pv <= 0.0 || pv >= 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "join_counts Free sampling requires p_black in (0, 1), got {pv}"
                        )));
                    }
                    pv
                }
                None => n1_f / n_f,
            };
            let q = 1.0 - p;
            let e_bb = 0.5 * s0 * p * p;
            let v_bb = (0.25 * (s1 * p * p * q * q + s2 * p * p * p * q)).max(0.0);
            let e_ww = 0.5 * s0 * q * q;
            let v_ww = (0.25 * (s1 * p * p * q * q + s2 * p * q * q * q)).max(0.0);
            let e_bw = s0 * p * q;
            let v_bw =
                (0.25 * (s2 * p * q * (1.0 - 4.0 * p * q) + 4.0 * s1 * p * p * q * q)).max(0.0);
            (e_bb, v_bb, e_ww, v_ww, e_bw, v_bw)
        }
        JoinSampling::NonFree => {
            let nf2 = desc_fact(n_f, 2);
            let nf3 = desc_fact(n_f, 3);
            let nf4 = desc_fact(n_f, 4);

            let r1_2 = desc_fact(n1_f, 2) / nf2;
            let r1_3 = desc_fact(n1_f, 3) / nf3;
            let r1_4 = desc_fact(n1_f, 4) / nf4;
            let e_bb = 0.5 * s0 * r1_2;
            let v_bb = (0.25 * (s1 * r1_2 + (s2 - 2.0 * s1) * r1_3 + (s0 * s0 + s1 - s2) * r1_4)
                - e_bb * e_bb)
                .max(0.0);

            let r0_2 = desc_fact(n0_f, 2) / nf2;
            let r0_3 = desc_fact(n0_f, 3) / nf3;
            let r0_4 = desc_fact(n0_f, 4) / nf4;
            let e_ww = 0.5 * s0 * r0_2;
            let v_ww = (0.25 * (s1 * r0_2 + (s2 - 2.0 * s1) * r0_3 + (s0 * s0 + s1 - s2) * r0_4)
                - e_ww * e_ww)
                .max(0.0);

            let e_bw = s0 * (n1_f * n0_f) / nf2;
            let cross4 = 4.0 * desc_fact(n1_f, 2) * desc_fact(n0_f, 2) / nf4;
            let v_bw = (0.25 * (s2 * (n1_f * n0_f / nf2) + (s0 * s0 + s1 - s2) * cross4)
                - e_bw * e_bw)
                .max(0.0);

            (e_bb, v_bb, e_ww, v_ww, e_bw, v_bw)
        }
    };

    let (p_perm_bb, p_perm_ww, p_perm_bw) = if permutations > 0 {
        let sims: Vec<(f64, f64, f64)> = (0..permutations)
            .into_par_iter()
            .map(|r| {
                let mut rng = SoRng::replicate_stream(seed, 0x4A4F_494E_4301, r as u64);
                let mut xp = x.to_vec();
                rng.shuffle(&mut xp);
                eval_join_counts(&xp, weights)
            })
            .collect();
        let bbs: Vec<f64> = sims.iter().map(|t| t.0).collect();
        let wws: Vec<f64> = sims.iter().map(|t| t.1).collect();
        let bws: Vec<f64> = sims.iter().map(|t| t.2).collect();
        (
            Some(summarize_permutations(bb_obs, &bbs, Alternative::TwoSided).0),
            Some(summarize_permutations(ww_obs, &wws, Alternative::TwoSided).0),
            Some(summarize_permutations(bw_obs, &bws, Alternative::TwoSided).0),
        )
    } else {
        (None, None, None)
    };

    let mk = |obs: f64, exp: f64, var: f64, pp: Option<f64>| {
        let z = standardized_z(obs, exp, var);
        JoinCountStat {
            observed: obs,
            expected: exp,
            variance: var,
            z_score: z,
            p_value: normal_p_value(z, Alternative::TwoSided),
            p_perm: pp,
        }
    };

    Ok(JoinCountsResult {
        bb: mk(bb_obs, e_bb, v_bb, p_perm_bb),
        ww: mk(ww_obs, e_ww, v_ww, p_perm_ww),
        bw: mk(bw_obs, e_bw, v_bw, p_perm_bw),
        n_black: n1,
        n_white: n0,
        sampling,
        permutations,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn validate_esda_inputs(
    ctx: &str,
    x: &[f64],
    weights: &SpatialWeights,
    min_n: usize,
) -> SoResult<usize> {
    let n = weights.n();
    if x.len() != n {
        return Err(SoError::DimensionMismatch {
            context: format!("{ctx} x"),
            expected: n,
            actual: x.len(),
        });
    }
    if n < min_n {
        return Err(SoError::InsufficientObservations {
            context: ctx.to_owned(),
            required: min_n,
            actual: n,
        });
    }
    validate_finite_slice("x", x)?;
    if weights.s0() <= 0.0 {
        return Err(SoError::InvalidInput(format!(
            "{ctx} requires weights with S0 > 0"
        )));
    }
    Ok(n)
}

fn centered_moments(x: &[f64], ctx: &str) -> SoResult<(Vec<f64>, f64, f64)> {
    let n_f = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n_f;
    let mut z = Vec::with_capacity(x.len());
    let mut s2 = 0.0_f64;
    let mut s4 = 0.0_f64;
    for &xi in x {
        let zi = xi - mean;
        let z2 = zi * zi;
        z.push(zi);
        s2 += z2;
        s4 += z2 * z2;
    }
    let m2 = s2 / n_f;
    if m2 <= 0.0 || !m2.is_finite() {
        return Err(SoError::InvalidInput(format!(
            "{ctx} requires non-constant input values"
        )));
    }
    let m4 = s4 / n_f;
    let b2 = m4 / (m2 * m2);
    Ok((z, m2, b2))
}

#[inline]
fn standardized_z(obs: f64, expected: f64, variance: f64) -> f64 {
    if variance > 0.0 && variance.is_finite() {
        (obs - expected) / variance.sqrt()
    } else if (obs - expected).abs() <= 1e-15 {
        0.0
    } else {
        f64::INFINITY.copysign(obs - expected)
    }
}

fn summarize_permutations(obs: f64, sims: &[f64], alternative: Alternative) -> (f64, f64) {
    let r = sims.len();
    let r_f = r as f64;
    let mean = sims.iter().sum::<f64>() / r_f;
    let var = if r > 1 {
        sims.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((r - 1) as f64)
    } else {
        0.0
    };
    let z_perm = standardized_z(obs, mean, var);

    let mut c_ge = 0usize;
    let mut c_le = 0usize;
    for &v in sims {
        if v >= obs {
            c_ge += 1;
        }
        if v <= obs {
            c_le += 1;
        }
    }
    let p_perm = match alternative {
        Alternative::Greater => ((c_ge + 1) as f64) / ((r + 1) as f64),
        Alternative::Less => ((c_le + 1) as f64) / ((r + 1) as f64),
        Alternative::TwoSided => {
            let folded = ((c_ge.min(c_le) + 1) as f64) / ((r + 1) as f64);
            (2.0 * folded).min(1.0)
        }
    };
    (p_perm, z_perm)
}

fn eval_join_counts(x: &[bool], weights: &SpatialWeights) -> (f64, f64, f64) {
    let n = x.len();
    let mut bb = 0.0_f64;
    let mut ww = 0.0_f64;
    let mut bw = 0.0_f64;
    for i in 0..n {
        let xi = x[i];
        let (cols, vals) = weights.row_entries(i);
        for (&j, &wij) in cols.iter().zip(vals.iter()) {
            if j == i {
                continue;
            }
            let xj = x[j];
            if xi && xj {
                bb += wij;
            } else if !xi && !xj {
                ww += wij;
            } else {
                bw += wij;
            }
        }
    }
    (0.5 * bb, 0.5 * ww, 0.5 * bw)
}

#[inline]
fn desc_fact(m: f64, k: usize) -> f64 {
    let mut prod = 1.0_f64;
    for r in 0..k {
        prod *= (m - (r as f64)).max(0.0);
    }
    prod
}
