//! Complex survey sampling design specification (`SurveyDesign`, `SurveyDesignBuilder`,
//! `FpcSpec`, `LonelyPsuPolicy`) with multi-stage nesting, finite-population corrections,
//! and weight-preserving domain subpopulations (`subset_domain`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use so_core::{ConfigBuilder, SoError, SoResult, validate_finite_slice};

use crate::calibration::CalibrationStep;

/// Self-representing (certainty) stratum threshold matching R `survey:::onestrat`.
pub(crate) const CERTAINTY_FPC_TOL: f64 = 1e-7;

/// Finite-population correction specification for one sampling stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "values", rename_all = "snake_case")]
pub enum FpcSpec {
    /// Total population cluster count $N_{h,s} \ge n_{h,s}$ (or $+\infty$ for with-replacement)
    /// supplied per observation (must be constant within each stratum at that stage).
    PopulationSize(Vec<f64>),
    /// Sampling fraction $f_{h,s} = n_{h,s} / N_{h,s} \in [0, 1]$ supplied per observation
    /// (must be constant within each stratum at that stage).
    SamplingFraction(Vec<f64>),
}

/// Handling rule for non-certainty strata containing only a single sampled PSU ($n_h = 1$,
/// $1 - f_h \ge 10^{-7}$), matching R `options(survey.lonely.psu = ...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LonelyPsuPolicy {
    /// Reject any non-certainty stratum with $n_h = 1$ via [`SoError::InsufficientObservations`].
    #[default]
    Fail,
    /// Treat lonely PSUs as certainty units contributing zero variance (`"certainty"` / `"remove"`).
    Certainty,
    /// Center lonely PSU totals on the grand stage PSU mean (`"adjust"`).
    Adjust,
    /// Replace lonely stratum variances with the mean across all non-lonely strata (`"average"`).
    Average,
}

/// Precomputed flat CSR stage index for $O(N k + G k^2)$ contiguous aggregation.
#[derive(Debug, Clone)]
pub(crate) struct StageIndex {
    /// Canonical stage stratum code for each observation (`0..n_strata`).
    pub(crate) stratum_code: Vec<usize>,
    /// Canonical stage cluster code for each observation (`0..n_clusters`), grouped contiguously
    /// by stratum so stratum `h` owns cluster codes `stratum_psu_offsets[h]..stratum_psu_offsets[h + 1]`.
    pub(crate) psu_code: Vec<u32>,
    /// CSR offsets into `0..n_clusters` for each stratum (`len == n_strata + 1`).
    pub(crate) stratum_psu_offsets: Vec<usize>,
    /// Number of full-design strata at this stage.
    pub(crate) n_strata: usize,
    /// Number of full-design clusters (PSUs/SSUs) at this stage.
    pub(crate) n_clusters: usize,
    /// Resolved sampling fraction $f_{h,s} \in [0, 1]$ per stratum (`1.0` when $1 - f_{h,s} < 10^{-7}$).
    pub(crate) fpc_fraction: Vec<f64>,
    /// For multi-stage recursion: for each cluster `c` at stage `s < S - 1`, the range of
    /// child strata at stage `s + 1` belonging to `c` (empty for the final stage).
    pub(crate) child_strata_by_cluster: Vec<Vec<usize>>,
    /// For multi-stage recursion (`s >= 1`): rows belonging to each stratum `h` at stage `s`.
    pub(crate) rows_by_stratum: Vec<Vec<usize>>,
}

/// Multi-stage stratified cluster survey sampling design.
///
/// Immutable value type carrying full-design cluster/stratum topology, sampling weights,
/// finite-population corrections, boolean domain indicator mask $I_i \in \{0, 1\}$, and any
/// post-calibration projection steps (applied in FIFO order during Taylor variance estimation).
#[derive(Debug, Clone)]
pub struct SurveyDesign {
    n_obs: usize,
    weights: Vec<f64>,
    domain_mask: Vec<bool>,
    lonely_psu: LonelyPsuPolicy,
    nest: bool,
    pub(crate) stages: Vec<StageIndex>,
    pub(crate) calibration_steps: Vec<CalibrationStep>,
}

/// Fluent configuration builder for [`SurveyDesign`] implementing [`ConfigBuilder`].
#[derive(Debug, Clone)]
pub struct SurveyDesignBuilder {
    n_obs: usize,
    ids: Option<Vec<Vec<usize>>>,
    stage_strata: Option<Vec<Option<Vec<usize>>>>,
    weights: Option<Vec<f64>>,
    probs: Option<Vec<f64>>,
    fpc: Option<Vec<FpcSpec>>,
    nest: bool,
    lonely_psu: LonelyPsuPolicy,
}

impl SurveyDesignBuilder {
    /// Start building a [`SurveyDesign`] for `n_obs` root frame observations.
    #[must_use]
    pub fn new(n_obs: usize) -> Self {
        Self {
            n_obs,
            ids: None,
            stage_strata: None,
            weights: None,
            probs: None,
            fpc: None,
            nest: false,
            lonely_psu: LonelyPsuPolicy::Fail,
        }
    }

    /// Specify multi-stage cluster identifiers (`ids[0]` = stage-1 PSUs, `ids[1]` = stage-2 SSUs, ...).
    #[must_use]
    pub fn with_ids(mut self, ids: Vec<Vec<usize>>) -> Self {
        self.ids = Some(ids);
        self
    }

    /// Specify single-stage Primary Sampling Unit (PSU) identifiers.
    #[must_use]
    pub fn with_psu(mut self, psu: Vec<usize>) -> Self {
        self.ids = Some(vec![psu]);
        self
    }

    /// Specify stage-1 stratum identifiers.
    #[must_use]
    pub fn with_strata(mut self, strata: Vec<usize>) -> Self {
        self.stage_strata = Some(vec![Some(strata)]);
        self
    }

    /// Specify per-stage optional stratum identifiers (`None` for stages without explicit strata).
    #[must_use]
    pub fn with_stage_strata(mut self, stage_strata: Vec<Option<Vec<usize>>>) -> Self {
        self.stage_strata = Some(stage_strata);
        self
    }

    /// Specify strictly positive finite sampling weights $w_i > 0$.
    #[must_use]
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = Some(weights);
        self
    }

    /// Specify inclusion probabilities $\pi_i \in (0, 1]$ (converted to $w_i = 1 / \pi_i$).
    #[must_use]
    pub fn with_probs(mut self, probs: Vec<f64>) -> Self {
        self.probs = Some(probs);
        self
    }

    /// Specify finite-population corrections across one or more stages.
    #[must_use]
    pub fn with_fpc(mut self, fpc: Vec<FpcSpec>) -> Self {
        self.fpc = Some(fpc);
        self
    }

    /// Specify a stage-1 finite-population correction.
    #[must_use]
    pub fn with_stage1_fpc(mut self, fpc: FpcSpec) -> Self {
        self.fpc = Some(vec![fpc]);
        self
    }

    /// Whether stage-1 PSU IDs are nested (re-labeled) within stage-1 strata (default `false`).
    #[must_use]
    pub const fn with_nest(mut self, nest: bool) -> Self {
        self.nest = nest;
        self
    }

    /// Set the lonely-PSU variance policy (default [`LonelyPsuPolicy::Fail`]).
    #[must_use]
    pub const fn with_lonely_psu(mut self, policy: LonelyPsuPolicy) -> Self {
        self.lonely_psu = policy;
        self
    }
}

impl ConfigBuilder for SurveyDesignBuilder {
    type Config = SurveyDesign;

    fn build(self) -> SoResult<Self::Config> {
        let n = self.n_obs;
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "SurveyDesign requires at least 1 observation".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Resolve weights from explicit `weights`, `probs`, or default uniform 1.0.
        let weights = match (self.weights, self.probs) {
            (Some(_), Some(_)) => {
                return Err(SoError::InvalidInput(
                    "SurveyDesignBuilder: specify either `weights` or `probs`, not both".to_owned(),
                ));
            }
            (Some(w), None) => {
                if w.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "SurveyDesign weights".to_owned(),
                        expected: n,
                        actual: w.len(),
                    });
                }
                validate_finite_slice("weights", &w)?;
                for (i, &wi) in w.iter().enumerate() {
                    if wi <= 0.0 {
                        return Err(SoError::InvalidInput(format!(
                            "SurveyDesign weights must be strictly positive, got weights[{i}] = {wi}"
                        )));
                    }
                }
                w
            }
            (None, Some(p)) => {
                if p.len() != n {
                    return Err(SoError::DimensionMismatch {
                        context: "SurveyDesign probs".to_owned(),
                        expected: n,
                        actual: p.len(),
                    });
                }
                validate_finite_slice("probs", &p)?;
                let mut w = Vec::with_capacity(n);
                for (i, &pi) in p.iter().enumerate() {
                    if pi <= 0.0 || pi > 1.0 {
                        return Err(SoError::InvalidInput(format!(
                            "SurveyDesign probs must lie in (0, 1], got probs[{i}] = {pi}"
                        )));
                    }
                    w.push(1.0 / pi);
                }
                w
            }
            (None, None) => vec![1.0_f64; n],
        };

        // Determine raw cluster IDs per stage.
        let raw_ids: Vec<Vec<usize>> = match self.ids {
            Some(ids) if !ids.is_empty() => {
                for (s, stage_ids) in ids.iter().enumerate() {
                    if stage_ids.len() != n {
                        return Err(SoError::DimensionMismatch {
                            context: format!("SurveyDesign ids stage {}", s + 1),
                            expected: n,
                            actual: stage_ids.len(),
                        });
                    }
                }
                ids
            }
            _ => vec![(0..n).collect()],
        };
        let n_stages = raw_ids.len();

        // Normalize stage_strata vector to length `n_stages`.
        let mut raw_strata: Vec<Option<Vec<usize>>> = match self.stage_strata {
            Some(ss) => {
                if ss.len() > n_stages {
                    return Err(SoError::DimensionMismatch {
                        context: "SurveyDesign stage_strata".to_owned(),
                        expected: n_stages,
                        actual: ss.len(),
                    });
                }
                for (s, opt) in ss.iter().enumerate() {
                    if let Some(st) = opt
                        && st.len() != n
                    {
                        return Err(SoError::DimensionMismatch {
                            context: format!("SurveyDesign strata stage {}", s + 1),
                            expected: n,
                            actual: st.len(),
                        });
                    }
                }
                ss
            }
            None => Vec::new(),
        };
        while raw_strata.len() < n_stages {
            raw_strata.push(None);
        }

        // Validate FPC specs length against `n_stages`.
        let fpc_specs = self.fpc.unwrap_or_default();
        if fpc_specs.len() > n_stages {
            return Err(SoError::DimensionMismatch {
                context: "SurveyDesign fpc stages".to_owned(),
                expected: n_stages,
                actual: fpc_specs.len(),
            });
        }

        // Canonicalize each stage in order.
        let mut stages: Vec<StageIndex> = Vec::with_capacity(n_stages);

        for s in 0..n_stages {
            // Canonicalize strata at stage s.
            let mut stratum_code = vec![0usize; n];
            let n_strata: usize;

            if s == 0 {
                if let Some(ref st) = raw_strata[0] {
                    let mut map: HashMap<usize, usize> = HashMap::new();
                    for i in 0..n {
                        let next_id = map.len();
                        let code = *map.entry(st[i]).or_insert(next_id);
                        stratum_code[i] = code;
                    }
                    n_strata = map.len();
                } else {
                    n_strata = 1;
                }
            } else {
                // Stages s >= 2 are always nested inside parent stage-(s-1) cluster.
                let parent_psu = &stages[s - 1].psu_code;
                let mut map: HashMap<(u32, usize), usize> = HashMap::new();
                for i in 0..n {
                    let raw_h = raw_strata[s].as_ref().map_or(0usize, |v| v[i]);
                    let next_id = map.len();
                    let code = *map.entry((parent_psu[i], raw_h)).or_insert(next_id);
                    stratum_code[i] = code;
                }
                n_strata = map.len();
            }

            // If stage 0 and nest == false, verify no raw PSU id spans multiple strata.
            if s == 0 && !self.nest && n_strata > 1 {
                let mut psu_stratum: HashMap<usize, usize> = HashMap::new();
                for i in 0..n {
                    let raw_p = raw_ids[0][i];
                    let h = stratum_code[i];
                    if let Some(&prev_h) = psu_stratum.get(&raw_p)
                        && prev_h != h
                    {
                        return Err(SoError::InvalidInput(format!(
                            "stage-1 PSU id {raw_p} appears in multiple strata ({prev_h} and {h}); set nest = true to relabel PSUs within strata"
                        )));
                    }
                    psu_stratum.insert(raw_p, h);
                }
            }

            // Collect unique clusters per stratum so clusters are numbered contiguously by stratum.
            let mut per_stratum_maps: Vec<HashMap<usize, usize>> =
                (0..n_strata).map(|_| HashMap::new()).collect();
            let mut local_psu = vec![0usize; n];
            for i in 0..n {
                let h = stratum_code[i];
                let raw_c = raw_ids[s][i];
                let map = &mut per_stratum_maps[h];
                let next_local = map.len();
                let loc = *map.entry(raw_c).or_insert(next_local);
                local_psu[i] = loc;
            }

            let mut stratum_psu_offsets = Vec::with_capacity(n_strata + 1);
            let mut total_clusters = 0usize;
            for map in &per_stratum_maps {
                stratum_psu_offsets.push(total_clusters);
                total_clusters += map.len();
            }
            stratum_psu_offsets.push(total_clusters);

            if total_clusters > (u32::MAX as usize) {
                return Err(SoError::InvalidInput(
                    "SurveyDesign exceeds maximum supported cluster count (u32::MAX)".to_owned(),
                ));
            }

            let mut psu_code = Vec::with_capacity(n);
            for i in 0..n {
                let h = stratum_code[i];
                let g = stratum_psu_offsets[h] + local_psu[i];
                psu_code.push(g as u32);
            }

            // Resolve FPC fraction per stratum at stage s.
            let fpc_fraction = if let Some(spec) = fpc_specs.get(s) {
                resolve_fpc_for_stage(spec, &stratum_code, &stratum_psu_offsets, n, s + 1)?
            } else {
                vec![0.0_f64; n_strata]
            };

            // For stages s >= 1, record rows per stratum and link parent clusters to child strata.
            let rows_by_stratum = if s > 0 {
                let mut rbs = vec![Vec::new(); n_strata];
                for (i, &h) in stratum_code.iter().enumerate() {
                    rbs[h].push(i);
                }
                rbs
            } else {
                Vec::new()
            };

            if s > 0 {
                let parent_n_clusters = stages[s - 1].n_clusters;
                let parent_psu = &stages[s - 1].psu_code;
                let mut children: Vec<Vec<usize>> = vec![Vec::new(); parent_n_clusters];
                let mut seen_strata = vec![false; n_strata];
                for i in 0..n {
                    let h = stratum_code[i];
                    if !seen_strata[h] {
                        seen_strata[h] = true;
                        let pc = parent_psu[i] as usize;
                        children[pc].push(h);
                    }
                }
                stages[s - 1].child_strata_by_cluster = children;
            }

            stages.push(StageIndex {
                stratum_code,
                psu_code,
                stratum_psu_offsets,
                n_strata,
                n_clusters: total_clusters,
                fpc_fraction,
                child_strata_by_cluster: Vec::new(),
                rows_by_stratum,
            });
        }

        Ok(SurveyDesign {
            n_obs: n,
            weights,
            domain_mask: vec![true; n],
            lonely_psu: self.lonely_psu,
            nest: self.nest,
            stages,
            calibration_steps: Vec::new(),
        })
    }
}

/// Resolve and validate an [`FpcSpec`] into per-stratum sampling fractions $f_{h,s} \in [0, 1]$.
fn resolve_fpc_for_stage(
    spec: &FpcSpec,
    stratum_code: &[usize],
    stratum_psu_offsets: &[usize],
    n_obs: usize,
    stage_num: usize,
) -> SoResult<Vec<f64>> {
    let n_strata = stratum_psu_offsets.len().saturating_sub(1);
    let mut fpc_fraction = vec![0.0_f64; n_strata];
    let mut stratum_seen: Vec<Option<f64>> = vec![None; n_strata];

    match spec {
        FpcSpec::PopulationSize(pop_sizes) => {
            if pop_sizes.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("FpcSpec::PopulationSize stage {stage_num}"),
                    expected: n_obs,
                    actual: pop_sizes.len(),
                });
            }
            for (i, &val) in pop_sizes.iter().enumerate() {
                if val.is_nan() || val == f64::NEG_INFINITY {
                    return Err(SoError::NonFiniteInput {
                        name: format!("fpc_pop_stage_{stage_num}"),
                        index: i,
                    });
                }
                if val <= 0.0 {
                    return Err(SoError::InvalidInput(format!(
                        "FpcSpec::PopulationSize must be positive (or +inf), got {val} at index {i}"
                    )));
                }
                let h = stratum_code[i];
                if let Some(prev) = stratum_seen[h] {
                    let same = (prev.is_infinite() && val.is_infinite())
                        || (prev.is_finite()
                            && val.is_finite()
                            && (prev - val).abs() <= 1e-12 * prev.abs().max(1.0));
                    if !same {
                        return Err(SoError::InvalidInput(format!(
                            "FpcSpec::PopulationSize must be constant within stage-{stage_num} stratum {h} (got {prev} and {val})"
                        )));
                    }
                } else {
                    stratum_seen[h] = Some(val);
                }
            }
            for h in 0..n_strata {
                let n_h = (stratum_psu_offsets[h + 1] - stratum_psu_offsets[h]) as f64;
                let pop_n = stratum_seen[h].unwrap_or(f64::INFINITY);
                if pop_n.is_infinite() {
                    fpc_fraction[h] = 0.0;
                } else {
                    if pop_n < n_h - 1e-12 {
                        return Err(SoError::InvalidInput(format!(
                            "FpcSpec::PopulationSize ({pop_n}) is smaller than sampled cluster count ({n_h}) in stage-{stage_num} stratum {h}"
                        )));
                    }
                    let mut f = (n_h / pop_n).clamp(0.0, 1.0);
                    if 1.0 - f < CERTAINTY_FPC_TOL {
                        f = 1.0;
                    }
                    fpc_fraction[h] = f;
                }
            }
        }
        FpcSpec::SamplingFraction(fracs) => {
            if fracs.len() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: format!("FpcSpec::SamplingFraction stage {stage_num}"),
                    expected: n_obs,
                    actual: fracs.len(),
                });
            }
            validate_finite_slice(&format!("fpc_frac_stage_{stage_num}"), fracs)?;
            for (i, &val) in fracs.iter().enumerate() {
                if !(0.0..=1.0).contains(&val) {
                    return Err(SoError::InvalidInput(format!(
                        "FpcSpec::SamplingFraction must lie in [0, 1], got {val} at index {i}"
                    )));
                }
                let h = stratum_code[i];
                if let Some(prev) = stratum_seen[h] {
                    if (prev - val).abs() > 1e-12 {
                        return Err(SoError::InvalidInput(format!(
                            "FpcSpec::SamplingFraction must be constant within stage-{stage_num} stratum {h} (got {prev} and {val})"
                        )));
                    }
                } else {
                    stratum_seen[h] = Some(val);
                }
            }
            for h in 0..n_strata {
                let mut f = stratum_seen[h].unwrap_or(0.0);
                if 1.0 - f < CERTAINTY_FPC_TOL {
                    f = 1.0;
                }
                fpc_fraction[h] = f;
            }
        }
    }

    Ok(fpc_fraction)
}

impl SurveyDesign {
    /// Start a fluent [`SurveyDesignBuilder`] for `n_obs` observations.
    #[must_use]
    pub fn builder(n_obs: usize) -> SurveyDesignBuilder {
        SurveyDesignBuilder::new(n_obs)
    }

    /// Construct a simple random sampling (element-level, single-stratum) design.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `n_obs == 0` or `weights` are invalid.
    pub fn srs(n_obs: usize, weights: Option<Vec<f64>>) -> SoResult<Self> {
        let mut b = Self::builder(n_obs);
        if let Some(w) = weights {
            b = b.with_weights(w);
        }
        b.build()
    }

    /// Total number of root frame observations $N$ (preserved across [`Self::subset_domain`]).
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// Number of active in-domain observations $|\mathcal{D}| = \#\{i : I_i = 1 \land w_i > 0\}$.
    #[must_use]
    pub fn n_active(&self) -> usize {
        self.domain_mask
            .iter()
            .zip(self.weights.iter())
            .filter(|&(&m, &w)| m && w > 0.0)
            .count()
    }

    /// Number of sampling stages $S \ge 1$.
    #[inline]
    #[must_use]
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }

    /// Number of full-design stage-1 strata $H_1$.
    #[inline]
    #[must_use]
    pub fn n_strata(&self) -> usize {
        self.stages[0].n_strata
    }

    /// Number of full-design stage-1 PSUs $G_1$.
    #[inline]
    #[must_use]
    pub fn n_psu(&self) -> usize {
        self.stages[0].n_clusters
    }

    /// Current root-aligned sampling weights $w_i$ (updated by calibration).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Root-aligned boolean domain indicator mask $I_i \in \{0, 1\}$.
    #[inline]
    #[must_use]
    pub fn domain_mask(&self) -> &[bool] {
        &self.domain_mask
    }

    /// Active lonely-PSU variance policy.
    #[inline]
    #[must_use]
    pub const fn lonely_psu(&self) -> LonelyPsuPolicy {
        self.lonely_psu
    }

    /// Whether stage-1 PSUs were nested within strata at construction.
    #[inline]
    #[must_use]
    pub const fn is_nested(&self) -> bool {
        self.nest
    }

    /// Whether this design carries one or more post-calibration steps.
    #[inline]
    #[must_use]
    pub fn is_calibrated(&self) -> bool {
        !self.calibration_steps.is_empty()
    }

    /// Exact design degrees of freedom matching R `degf.survey.design2`:
    ///
    /// $$\text{df} = \#\{\text{distinct stage-1 PSUs } c_{i,1} : i \in \mathcal{D}\} - \#\{\text{distinct stage-1 strata } h_{i,1} : i \in \mathcal{D}\}.$$
    #[must_use]
    pub fn degf(&self) -> usize {
        let s0 = &self.stages[0];
        let mut active_psus: HashSet<u32> = HashSet::new();
        let mut active_strata: HashSet<usize> = HashSet::new();
        for i in 0..self.n_obs {
            if self.domain_mask[i] && self.weights[i] > 0.0 {
                active_psus.insert(s0.psu_code[i]);
                active_strata.insert(s0.stratum_code[i]);
            }
        }
        active_psus.len().saturating_sub(active_strata.len())
    }

    /// Kish effective sample size over active domain units $\mathcal{D}$:
    ///
    /// $$n_{\text{eff}} = \frac{\left(\sum_{i \in \mathcal{D}} w_i\right)^2}{\sum_{i \in \mathcal{D}} w_i^2}.$$
    #[must_use]
    pub fn kish_n_eff(&self) -> f64 {
        let mut sum_w = 0.0_f64;
        let mut sum_w2 = 0.0_f64;
        for i in 0..self.n_obs {
            if self.domain_mask[i] && self.weights[i] > 0.0 {
                let w = self.weights[i];
                sum_w += w;
                sum_w2 += w * w;
            }
        }
        if sum_w2 > 0.0 {
            (sum_w * sum_w) / sum_w2
        } else {
            0.0
        }
    }

    /// Create a true weight-preserving domain subpopulation design without dropping rows
    /// or altering full-design stratum/PSU counts $n_{h,s}$ (matching R `survey::subset`).
    ///
    /// Repeated calls intersect the boolean domain mask: $I_i^{\text{new}} = I_i^{\text{old}} \land \text{mask}_i$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `mask.len() != self.n_obs()`.
    pub fn subset_domain(&self, mask: &[bool]) -> SoResult<Self> {
        if mask.len() != self.n_obs {
            return Err(SoError::DimensionMismatch {
                context: "SurveyDesign::subset_domain mask".to_owned(),
                expected: self.n_obs,
                actual: mask.len(),
            });
        }
        let mut out = self.clone();
        for (cur, &keep) in out.domain_mask.iter_mut().zip(mask.iter()) {
            *cur = *cur && keep;
        }
        Ok(out)
    }

    /// Return a cloned design with an updated [`LonelyPsuPolicy`].
    #[must_use]
    pub fn with_lonely_psu(&self, policy: LonelyPsuPolicy) -> Self {
        let mut out = self.clone();
        out.lonely_psu = policy;
        out
    }

    /// Internal helper creating a calibrated copy with new weights and an appended calibration step.
    pub(crate) fn with_calibration_step(
        &self,
        new_weights: Vec<f64>,
        step: CalibrationStep,
    ) -> Self {
        let mut out = self.clone();
        out.weights = new_weights;
        out.calibration_steps.push(step);
        out
    }
}
