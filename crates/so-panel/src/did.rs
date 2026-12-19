//! Modern staggered Difference-in-Differences, event studies, and parallel-trends
//! sensitivity analysis:
//! - [`CallawaySantAnna`] (Callaway & Sant'Anna 2021): Never-Treated & Not-Yet-Treated controls,
//!   Outcome Regression / Stabilized Hajek IPW / Sant'Anna–Zhao Doubly Robust $\mathrm{ATT}(g, t)$,
//!   exact analytical influence functions, Rayon-parallel deterministic multiplier bootstrap
//!   simultaneous uniform confidence bands, and Simple / Dynamic / Group / Calendar aggregations.
//! - [`SunAbraham`] (Sun & Abraham 2021): cohort-interacted TWFE with exact cohort-share weighting
//!   and clustered Delta-method inference.
//! - [`BorusyakImputation`] (Borusyak, Jaravel & Spiess 2024): exact untreated-only 2-way FE
//!   imputation via [`so_linalg::HdfeSpec`] + bipartite spanning-tree FE recovery + exact BJS
//!   conservative variance estimator.
//! - [`EventStudy`]: canonical TWFE dynamic event study with joint pre-trend Wald $F$-test.
//! - [`HonestDidSensitivity`] (Rambachan & Roth 2023): $\Delta^{\text{RM}}(\bar{M})$ and
//!   $\Delta^{\text{SD}}(M)$ identified-set bounds via [`so_optim::solve_lp`] and robust CIs.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, HypothesisTest, SoError, SoResult, SoRng, SummaryTable, validate_finite_slice,
    validate_non_negative, validate_positive,
};
use so_dist::{ContinuousDist, Normal};
use so_linalg::{
    HdfeSpec, Mat, MatRef, col_ref_from_slice, col_to_vec, mat_mul, mat_mul_t, mat_vec_mul,
    validate_finite_mat,
};
use so_optim::{IpmConfig, brent_root, solve_lp};
use so_reg::{DiscreteConfig, LogitModel};

use crate::panel::{FeOlsConfig, FeOlsModel, PanelVcovSpec};
use crate::utils::{
    CoefTableInput, build_summary_table, column_equilibrated_qr, invert_symmetric,
    normal_two_sided_p, quad_form, quantile_type7, serde_mat, symmetrize, validate_alpha,
    wald_linear_test,
};

// ============================================================================
// 1. Callaway & Sant'Anna (2021) Group-Time ATT(g, t)
// ============================================================================

/// Control-group definition for [`CallawaySantAnna`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ControlGroup {
    /// Only units that are never treated ($G_i = \infty$).
    #[default]
    NeverTreated,
    /// Never-treated units plus units not yet treated by $\max(t, g)$ ($G_i > \max(t, g)$).
    NotYetTreated,
}

/// Estimation method for [`CallawaySantAnna`] conditional on covariates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DidEstMethod {
    /// Linear Outcome Regression on control-group outcome changes.
    OutcomeRegression,
    /// Stabilized Hajek Inverse Probability Weighting via [`so_reg::LogitModel`].
    IpWeighting,
    /// Sant'Anna & Zhao (2020) Doubly Robust (OR + stabilized Hajek IPW; default).
    #[default]
    DoublyRobust,
}

/// Aggregation target for [`CallawaySantAnnaFit::aggregate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DidAggregation {
    /// Cohort-size weighted overall post-treatment ATT across all $t \ge g$.
    Simple,
    /// Dynamic event-study aggregation $\mathrm{ATT}(e)$ by relative time $e = t - g$.
    Dynamic,
    /// Group-specific average post-treatment $\mathrm{ATT}(g)$ by adoption cohort $g$.
    Group,
    /// Calendar-time average post-treatment $\mathrm{ATT}(t)$ by period $t$.
    Calendar,
}

/// Configuration for [`CallawaySantAnna`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallawaySantAnnaConfig {
    /// Comparison group (`NeverTreated` or `NotYetTreated`).
    pub control_group: ControlGroup,
    /// Estimation method (`OutcomeRegression`, `IpWeighting`, or `DoublyRobust`).
    pub method: DidEstMethod,
    /// Use universal base period $g - 1$ for all $t$ (`true`), or CS2021 varying base period
    /// ($t - 1$ for pre-treatment $t < g$, $g - 1$ for post-treatment $t \ge g$; default `false`).
    pub base_period_universal: bool,
    /// Number of Mammen multiplier bootstrap draws for uniform confidence bands (default `999`).
    pub n_boot: usize,
    /// Deterministic RNG seed for multiplier bootstrap (default `42`).
    pub seed: u64,
    /// Significance level for pointwise and uniform CIs (default `0.05`).
    pub alpha: f64,
    /// Propensity score trimming threshold $\epsilon \in (0, 0.25)$ (default `1e-4`).
    pub pscore_trim: f64,
}

impl Default for CallawaySantAnnaConfig {
    fn default() -> Self {
        Self {
            control_group: ControlGroup::NeverTreated,
            method: DidEstMethod::DoublyRobust,
            base_period_universal: false,
            n_boot: 999,
            seed: 42,
            alpha: 0.05,
            pscore_trim: 1e-4,
        }
    }
}

impl CallawaySantAnnaConfig {
    fn validate(&self) -> SoResult<()> {
        validate_alpha(self.alpha)?;
        if self.n_boot < 10 {
            return Err(SoError::InvalidInput(format!(
                "CallawaySantAnnaConfig::n_boot must be at least 10, got {}",
                self.n_boot
            )));
        }
        validate_positive("pscore_trim", self.pscore_trim)?;
        if self.pscore_trim >= 0.25 {
            return Err(SoError::InvalidInput(format!(
                "pscore_trim must lie in (0, 0.25), got {}",
                self.pscore_trim
            )));
        }
        Ok(())
    }
}

/// Single estimated $(g, t)$ group-time average treatment effect cell.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttGtCell {
    /// Treatment cohort adoption period $g$.
    pub group: usize,
    /// Calendar time period $t$.
    pub time: usize,
    /// Base reference period $t_{\text{base}}$.
    pub base_period: usize,
    /// Relative event time $e = t - g$ (in sorted period index steps).
    pub event_time: isize,
    /// Point estimate $\widehat{\mathrm{ATT}}(g, t)$.
    pub att: f64,
    /// Analytical influence-function pointwise standard error.
    pub std_error: f64,
    /// Pointwise $z$-statistic.
    pub z_value: f64,
    /// Pointwise two-sided $p$-value.
    pub p_value: f64,
    /// Pointwise $(1 - \alpha)$ confidence interval.
    pub pointwise_ci: ConfInt,
    /// Simultaneous uniform $(1 - \alpha)$ confidence band ($\pm c_\alpha \widehat{\mathrm{SE}}$).
    pub uniform_ci: ConfInt,
    /// Number of active treated units in cohort $g$ observed at both $t$ and $t_{\text{base}}$.
    pub n_treated: usize,
    /// Number of active control units observed at both $t$ and $t_{\text{base}}$.
    pub n_control: usize,
}

/// Single entry inside an aggregated [`DidAggregationResult`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DidAggEntry {
    /// Label (`"overall"`, event time `"e"`, cohort `"g"`, or calendar period `"t"`).
    pub label: String,
    /// Numeric key (event time $e$, cohort $g$, calendar time $t$, or `0` for overall).
    pub key: isize,
    /// Aggregated ATT estimate.
    pub att: f64,
    /// Analytical influence-function standard error.
    pub std_error: f64,
    /// $z$-statistic.
    pub z_value: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Pointwise $(1 - \alpha)$ confidence interval.
    pub pointwise_ci: ConfInt,
    /// Simultaneous uniform $(1 - \alpha)$ confidence band across entries.
    pub uniform_ci: ConfInt,
}

/// Result returned by [`CallawaySantAnnaFit::aggregate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DidAggregationResult {
    /// Aggregation type performed.
    pub kind: DidAggregation,
    /// Overall scalar summary ATT across post-treatment entries.
    pub overall_att: f64,
    /// Standard error of `overall_att`.
    pub overall_se: f64,
    /// Two-sided p-value of `overall_att`.
    pub overall_p_value: f64,
    /// Confidence interval for `overall_att`.
    pub overall_ci: ConfInt,
    /// Multiplier bootstrap simultaneous critical value $c_\alpha$ across `entries`.
    pub crit_val: f64,
    /// Per-key aggregated entries (`Simple` contains a single `"overall"` entry).
    pub entries: Vec<DidAggEntry>,
}

/// Fitted Callaway & Sant'Anna (2021) staggered DiD result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallawaySantAnnaFit {
    /// All estimated $(g, t)$ cells ordered deterministically by `(group, time)`.
    pub cells: Vec<AttGtCell>,
    /// Multiplier bootstrap simultaneous critical value $c_\alpha$ across all $(g, t)$ cells.
    pub crit_val: f64,
    /// Unit-level influence function matrix $\Psi \in \mathbb{R}^{N \times M_{\text{cells}}}$.
    #[serde(with = "serde_mat")]
    pub influence_functions: Mat<f64>,
    /// Number of unique units $N$.
    pub n_units: usize,
    /// Sorted unique time periods in the panel.
    pub time_periods: Vec<usize>,
    /// Distinct treated cohorts included in estimation.
    pub cohorts: Vec<usize>,
    /// Estimation method used.
    pub method: DidEstMethod,
    /// Control group definition used.
    pub control_group: ControlGroup,
    /// Per-unit `first_treat` aligned with rows of `influence_functions`.
    unit_first_treat: Vec<Option<usize>>,
    alpha: f64,
    n_boot: usize,
    seed: u64,
}

impl CallawaySantAnnaFit {
    /// Aggregate $(g, t)$ group-time effects into `Simple`, `Dynamic` (event study),
    /// `Group`, or `Calendar` summaries with exact influence-function SEs and simultaneous bands.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if no post-treatment cells exist for the requested aggregation.
    pub fn aggregate(&self, kind: DidAggregation) -> SoResult<DidAggregationResult> {
        let n = self.n_units;
        let nf = n as f64;
        let level = 1.0 - self.alpha;
        let z_crit = Normal::standard().ppf(1.0 - 0.5 * self.alpha);

        // Cohort unit counts P(G = g).
        let mut cohort_counts: BTreeMap<usize, usize> = BTreeMap::new();
        for g in self.unit_first_treat.iter().flatten() {
            *cohort_counts.entry(*g).or_insert(0) += 1;
        }

        // Partition cell indices into aggregation buckets: (key, label, cell_indices).
        let buckets: Vec<(isize, String, Vec<usize>)> = match kind {
            DidAggregation::Simple => {
                let post: Vec<usize> = self
                    .cells
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, c)| (c.event_time >= 0).then_some(idx))
                    .collect();
                if post.is_empty() {
                    return Err(SoError::InsufficientObservations {
                        context: "CallawaySantAnna Simple aggregation post-treatment cells"
                            .to_owned(),
                        required: 1,
                        actual: 0,
                    });
                }
                vec![(0, "overall".to_owned(), post)]
            }
            DidAggregation::Dynamic => {
                let mut map: BTreeMap<isize, Vec<usize>> = BTreeMap::new();
                for (idx, c) in self.cells.iter().enumerate() {
                    map.entry(c.event_time).or_default().push(idx);
                }
                map.into_iter()
                    .map(|(e, idxs)| (e, format!("e={e}"), idxs))
                    .collect()
            }
            DidAggregation::Group => {
                let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (idx, c) in self.cells.iter().enumerate() {
                    if c.event_time >= 0 {
                        map.entry(c.group).or_default().push(idx);
                    }
                }
                map.into_iter()
                    .map(|(g, idxs)| (g as isize, format!("g={g}"), idxs))
                    .collect()
            }
            DidAggregation::Calendar => {
                let mut map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for (idx, c) in self.cells.iter().enumerate() {
                    if c.event_time >= 0 {
                        map.entry(c.time).or_default().push(idx);
                    }
                }
                map.into_iter()
                    .map(|(t, idxs)| (t as isize, format!("t={t}"), idxs))
                    .collect()
            }
        };

        if buckets.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: format!("CallawaySantAnna {kind:?} aggregation"),
                required: 1,
                actual: 0,
            });
        }

        let m_entries = buckets.len();
        let mut agg_atts = Vec::with_capacity(m_entries);
        let mut agg_ses = Vec::with_capacity(m_entries);
        let mut agg_inf = Mat::<f64>::zeros(n, m_entries);

        for (b_idx, (_, _, cell_idxs)) in buckets.iter().enumerate() {
            let weights_raw: Vec<f64> = cell_idxs
                .iter()
                .map(|&ci| {
                    let g = self.cells[ci].group;
                    cohort_counts.get(&g).copied().unwrap_or(1) as f64
                })
                .collect();
            let w_sum: f64 = weights_raw.iter().sum();
            let weights: Vec<f64> = weights_raw.iter().map(|&w| w / w_sum).collect();

            let att_b: f64 = cell_idxs
                .iter()
                .zip(weights.iter())
                .map(|(&ci, &w)| w * self.cells[ci].att)
                .sum();
            agg_atts.push(att_b);

            // Influence function combining cell IFs and cohort-share estimation error (CS2021 eq 3.10).
            let mut var_acc = 0.0_f64;
            for i in 0..n {
                let mut psi_i = 0.0_f64;
                for (&ci, &w) in cell_idxs.iter().zip(weights.iter()) {
                    psi_i += w * self.influence_functions[(i, ci)];
                    // Weight estimation term: (1(G_i = g) - p_g) / (sum_k p_{g_k}) * (ATT_ci - att_b)
                    let g = self.cells[ci].group;
                    let ind_g = if self.unit_first_treat[i] == Some(g) {
                        1.0
                    } else {
                        0.0
                    };
                    let p_g = (cohort_counts.get(&g).copied().unwrap_or(0) as f64) / nf;
                    let denom_p = w_sum / nf;
                    if denom_p > 1e-15 {
                        psi_i += ((ind_g - p_g) / denom_p) * (self.cells[ci].att - att_b);
                    }
                }
                agg_inf[(i, b_idx)] = psi_i;
                var_acc += psi_i * psi_i;
            }
            let se_b = (var_acc / (nf * nf)).max(0.0).sqrt();
            agg_ses.push(se_b);
        }

        let crit_val = if m_entries == 1 {
            z_crit
        } else {
            multiplier_bootstrap_crit(
                agg_inf.as_ref(),
                &agg_ses,
                self.n_boot,
                self.seed.wrapping_add(17),
                self.alpha,
            )?
            .max(z_crit)
        };

        let mut entries = Vec::with_capacity(m_entries);
        for (b_idx, (key, label, _)) in buckets.iter().enumerate() {
            let att = agg_atts[b_idx];
            let se = agg_ses[b_idx];
            let z = if se > 0.0 { att / se } else { 0.0 };
            let p_value = normal_two_sided_p(z);
            let pw_ci = ConfInt::new(att - z_crit * se, att + z_crit * se, level)?;
            let unif_ci = ConfInt::new(att - crit_val * se, att + crit_val * se, level)?;
            entries.push(DidAggEntry {
                label: label.clone(),
                key: *key,
                att,
                std_error: se,
                z_value: z,
                p_value,
                pointwise_ci: pw_ci,
                uniform_ci: unif_ci,
            });
        }

        // Overall post-treatment scalar summary across post-treatment entries.
        let post_entry_idxs: Vec<usize> = match kind {
            DidAggregation::Dynamic => entries
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (e.key >= 0).then_some(i))
                .collect(),
            _ => (0..m_entries).collect(),
        };
        let (overall_att, overall_se) = if post_entry_idxs.is_empty() {
            (0.0, 0.0)
        } else {
            let w_o = 1.0 / (post_entry_idxs.len() as f64);
            let oa: f64 = post_entry_idxs.iter().map(|&idx| w_o * agg_atts[idx]).sum();
            let mut var_o = 0.0_f64;
            for i in 0..n {
                let mut psi = 0.0_f64;
                for &idx in &post_entry_idxs {
                    psi += w_o * agg_inf[(i, idx)];
                }
                var_o += psi * psi;
            }
            (oa, (var_o / (nf * nf)).max(0.0).sqrt())
        };
        let overall_z = if overall_se > 0.0 {
            overall_att / overall_se
        } else {
            0.0
        };
        let overall_p_value = normal_two_sided_p(overall_z);
        let overall_ci = ConfInt::new(
            overall_att - z_crit * overall_se,
            overall_att + z_crit * overall_se,
            level,
        )?;

        Ok(DidAggregationResult {
            kind,
            overall_att,
            overall_se,
            overall_p_value,
            overall_ci,
            crit_val,
            entries,
        })
    }

    /// Format $(g, t)$ group-time estimates as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let names: Vec<String> = self
            .cells
            .iter()
            .map(|c| format!("ATT(g={},t={})", c.group, c.time))
            .collect();
        let ests: Vec<f64> = self.cells.iter().map(|c| c.att).collect();
        let ses: Vec<f64> = self.cells.iter().map(|c| c.std_error).collect();
        let zs: Vec<f64> = self.cells.iter().map(|c| c.z_value).collect();
        let ps: Vec<f64> = self.cells.iter().map(|c| c.p_value).collect();
        let cis: Vec<ConfInt> = self.cells.iter().map(|c| c.uniform_ci).collect();

        let metadata = vec![
            ("Units (N)".to_owned(), format!("{}", self.n_units)),
            (
                "Control group".to_owned(),
                format!("{:?}", self.control_group),
            ),
            ("Method".to_owned(), format!("{:?}", self.method)),
            (
                "Simultaneous c_alpha".to_owned(),
                format!("{:.4}", self.crit_val),
            ),
        ];
        let coefs = CoefTableInput {
            names: &names,
            estimates: &ests,
            std_errors: &ses,
            statistics: &zs,
            p_values: &ps,
            conf_int: &cis,
        };
        build_summary_table(
            "Callaway-Sant'Anna Group-Time ATT(g, t)",
            metadata,
            &coefs,
            vec![
                "Confidence intervals report simultaneous uniform multiplier-bootstrap bands."
                    .to_owned(),
            ],
        )
    }
}

/// Callaway & Sant'Anna (2021) staggered Difference-in-Differences estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct CallawaySantAnna;

impl CallawaySantAnna {
    /// Estimate all $(g, t)$ group-time average treatment effects with analytical influence
    /// functions and Rayon-parallel deterministic multiplier bootstrap uniform bands.
    ///
    /// `first_treat[row]` is `None` for never-treated units or `Some(g)` for units first treated
    /// in period `g` (must be constant within each unit).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, inconsistent `first_treat` within a unit,
    /// duplicate `(unit, time)` pairs, or no estimable `(g, t)` cells.
    pub fn fit(
        y: &[f64],
        unit_id: &[usize],
        time_id: &[usize],
        first_treat: &[Option<usize>],
        covariates: Option<MatRef<'_, f64>>,
        config: &CallawaySantAnnaConfig,
    ) -> SoResult<CallawaySantAnnaFit> {
        config.validate()?;
        let n_obs = y.len();
        if n_obs == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CallawaySantAnna::fit".to_owned(),
                required: 4,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;
        if unit_id.len() != n_obs || time_id.len() != n_obs || first_treat.len() != n_obs {
            return Err(SoError::DimensionMismatch {
                context: "CallawaySantAnna panel identifiers".to_owned(),
                expected: n_obs,
                actual: unit_id.len().min(time_id.len()).min(first_treat.len()),
            });
        }
        let k_cov = if let Some(x) = covariates {
            if x.nrows() != n_obs {
                return Err(SoError::DimensionMismatch {
                    context: "CallawaySantAnna covariates rows".to_owned(),
                    expected: n_obs,
                    actual: x.nrows(),
                });
            }
            validate_finite_mat("covariates", x)?;
            x.ncols()
        } else {
            0usize
        };

        // Sorted unique units and time periods.
        let unique_units: Vec<usize> = unit_id
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let unique_times: Vec<usize> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let n_units = unique_units.len();
        let n_times = unique_times.len();
        if n_units < 2 || n_times < 2 {
            return Err(SoError::InsufficientObservations {
                context: "CallawaySantAnna panel dimensions".to_owned(),
                required: 2,
                actual: n_units.min(n_times),
            });
        }

        let unit_to_idx: BTreeMap<usize, usize> = unique_units
            .iter()
            .enumerate()
            .map(|(i, &u)| (u, i))
            .collect();
        let time_to_idx: BTreeMap<usize, usize> = unique_times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        // Populate panel grid: obs_grid[u_idx][t_idx] = Some(orig_row).
        let mut obs_grid = vec![vec![None::<usize>; n_times]; n_units];
        let mut unit_ft: Vec<Option<Option<usize>>> = vec![None; n_units];

        for (row, ((&u, &t), &ft)) in unit_id
            .iter()
            .zip(time_id.iter())
            .zip(first_treat.iter())
            .enumerate()
        {
            let ui = unit_to_idx[&u];
            let ti = time_to_idx[&t];
            if obs_grid[ui][ti].is_some() {
                return Err(SoError::InvalidInput(format!(
                    "CallawaySantAnna: duplicate (unit={u}, time={t}) observation"
                )));
            }
            obs_grid[ui][ti] = Some(row);
            if let Some(prev_ft) = unit_ft[ui] {
                if prev_ft != ft {
                    return Err(SoError::InvalidInput(format!(
                        "CallawaySantAnna: unit {u} has inconsistent first_treat values ({prev_ft:?} vs {ft:?})"
                    )));
                }
            } else {
                unit_ft[ui] = Some(ft);
            }
        }

        let unit_first_treat: Vec<Option<usize>> =
            unit_ft.into_iter().map(|opt| opt.flatten()).collect();

        // Eligible treated cohorts g > t_0 (must have at least one pre-treatment period).
        let t0 = unique_times[0];
        let cohorts: Vec<usize> = unit_first_treat
            .iter()
            .flatten()
            .copied()
            .filter(|&g| g > t0 && time_to_idx.contains_key(&g))
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();

        if cohorts.is_empty() {
            return Err(SoError::InvalidInput(
                "CallawaySantAnna: no treated cohorts with pre-treatment periods found".to_owned(),
            ));
        }

        let mut raw_cells: Vec<(AttGtCell, Vec<f64>)> = Vec::new();
        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let level = 1.0 - config.alpha;

        for &g in &cohorts {
            let g_idx = time_to_idx[&g];
            for (t_idx, &t) in unique_times.iter().enumerate() {
                let base_idx = if !config.base_period_universal && t < g {
                    if t_idx == 0 {
                        continue;
                    }
                    t_idx - 1
                } else {
                    if g_idx == 0 {
                        continue;
                    }
                    g_idx - 1
                };
                if t_idx == base_idx {
                    continue;
                }
                let base_period = unique_times[base_idx];

                let mut d_ind = vec![0.0_f64; n_units];
                let mut c_ind = vec![0.0_f64; n_units];
                let mut dy = vec![0.0_f64; n_units];
                let mut active_units = Vec::new();
                let mut n_tr = 0usize;
                let mut n_co = 0usize;

                for ui in 0..n_units {
                    let (Some(r_t), Some(r_b)) = (obs_grid[ui][t_idx], obs_grid[ui][base_idx])
                    else {
                        continue;
                    };
                    let ft_u = unit_first_treat[ui];
                    let is_tr = ft_u == Some(g);
                    let is_co = match config.control_group {
                        ControlGroup::NeverTreated => ft_u.is_none(),
                        ControlGroup::NotYetTreated => match ft_u {
                            None => true,
                            Some(gu) => gu > t.max(g),
                        },
                    };
                    if is_tr || is_co {
                        dy[ui] = y[r_t] - y[r_b];
                        if is_tr {
                            d_ind[ui] = 1.0;
                            n_tr += 1;
                        } else {
                            c_ind[ui] = 1.0;
                            n_co += 1;
                        }
                        active_units.push((ui, r_b));
                    }
                }

                if n_tr < 1 || n_co < 1 {
                    continue;
                }

                let (att, psi) = if k_cov == 0 {
                    cs_cell_no_covariates(&dy, &d_ind, &c_ind)?
                } else if let Some(cov_mat) = covariates {
                    cs_cell_with_covariates(&dy, &d_ind, &c_ind, &active_units, cov_mat, config)?
                } else {
                    cs_cell_no_covariates(&dy, &d_ind, &c_ind)?
                };

                let nf = n_units as f64;
                let se = (psi.iter().map(|&v| v * v).sum::<f64>() / (nf * nf))
                    .max(0.0)
                    .sqrt();
                let z = if se > 0.0 { att / se } else { 0.0 };
                let p_value = normal_two_sided_p(z);
                let pw_ci = ConfInt::new(att - z_crit * se, att + z_crit * se, level)?;
                let event_time = (t_idx as isize) - (g_idx as isize);

                let cell = AttGtCell {
                    group: g,
                    time: t,
                    base_period,
                    event_time,
                    att,
                    std_error: se,
                    z_value: z,
                    p_value,
                    pointwise_ci: pw_ci,
                    uniform_ci: pw_ci,
                    n_treated: n_tr,
                    n_control: n_co,
                };
                raw_cells.push((cell, psi));
            }
        }

        let m_cells = raw_cells.len();
        if m_cells == 0 {
            return Err(SoError::InsufficientObservations {
                context: "CallawaySantAnna estimable (g, t) cells".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let mut inf_mat = Mat::<f64>::zeros(n_units, m_cells);
        let mut cells = Vec::with_capacity(m_cells);
        let mut ses = Vec::with_capacity(m_cells);
        for (c_idx, (cell, psi)) in raw_cells.into_iter().enumerate() {
            for (u_idx, &val) in psi.iter().enumerate() {
                inf_mat[(u_idx, c_idx)] = val;
            }
            ses.push(cell.std_error);
            cells.push(cell);
        }

        let crit_val = multiplier_bootstrap_crit(
            inf_mat.as_ref(),
            &ses,
            config.n_boot,
            config.seed,
            config.alpha,
        )?
        .max(z_crit);

        for cell in &mut cells {
            cell.uniform_ci = ConfInt::new(
                cell.att - crit_val * cell.std_error,
                cell.att + crit_val * cell.std_error,
                level,
            )?;
        }

        Ok(CallawaySantAnnaFit {
            cells,
            crit_val,
            influence_functions: inf_mat,
            n_units,
            time_periods: unique_times,
            cohorts,
            method: config.method,
            control_group: config.control_group,
            unit_first_treat,
            alpha: config.alpha,
            n_boot: config.n_boot,
            seed: config.seed,
        })
    }
}

fn cs_cell_no_covariates(dy: &[f64], d_ind: &[f64], c_ind: &[f64]) -> SoResult<(f64, Vec<f64>)> {
    let n = dy.len();
    let nf = n as f64;
    let p_d = d_ind.iter().sum::<f64>() / nf;
    let p_c = c_ind.iter().sum::<f64>() / nf;
    if p_d <= 0.0 || p_c <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "CallawaySantAnna (g, t) cell".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let mean_d = dy
        .iter()
        .zip(d_ind.iter())
        .map(|(&y, &d)| y * d)
        .sum::<f64>()
        / (p_d * nf);
    let mean_c = dy
        .iter()
        .zip(c_ind.iter())
        .map(|(&y, &c)| y * c)
        .sum::<f64>()
        / (p_c * nf);
    let att = mean_d - mean_c;

    let psi: Vec<f64> = (0..n)
        .map(|i| (d_ind[i] / p_d) * (dy[i] - mean_d) - (c_ind[i] / p_c) * (dy[i] - mean_c))
        .collect();
    Ok((att, psi))
}

fn cs_cell_with_covariates(
    dy: &[f64],
    d_ind: &[f64],
    c_ind: &[f64],
    active_units: &[(usize, usize)],
    covariates: MatRef<'_, f64>,
    config: &CallawaySantAnnaConfig,
) -> SoResult<(f64, Vec<f64>)> {
    let n = dy.len();
    let nf = n as f64;
    let k_cov = covariates.ncols();
    let p_dim = 1 + k_cov;
    let m_act = active_units.len();

    // Build active covariate matrix with intercept [1, X_{i, t_base}].
    let x_act = Mat::from_fn(m_act, p_dim, |r, j| {
        if j == 0 {
            1.0
        } else {
            covariates[(active_units[r].1, j - 1)]
        }
    });
    let d_act: Vec<f64> = active_units.iter().map(|&(u, _)| d_ind[u]).collect();

    // Outcome regression m_0(X) fit strictly on control units in S_{g, t}.
    let fit_or = || -> SoResult<(Vec<f64>, Mat<f64>)> {
        let ctrl_rows: Vec<usize> = active_units
            .iter()
            .enumerate()
            .filter_map(|(r, &(u, _))| (c_ind[u] > 0.5).then_some(r))
            .collect();
        let nc = ctrl_rows.len();
        if nc < p_dim {
            return Err(SoError::InsufficientObservations {
                context: "CallawaySantAnna outcome regression control units".to_owned(),
                required: p_dim,
                actual: nc,
            });
        }
        let xc = Mat::from_fn(nc, p_dim, |r, j| x_act[(ctrl_rows[r], j)]);
        let yc: Vec<f64> = ctrl_rows.iter().map(|&r| dy[active_units[r].0]).collect();
        let (qr, _, sc) = column_equilibrated_qr(xc.as_ref())?;
        let beta0_eq = col_to_vec(qr.solve_ls(col_ref_from_slice(&yc))?.as_ref());
        let beta0: Vec<f64> = beta0_eq
            .into_iter()
            .zip(sc.iter())
            .map(|(b, &s)| b / s)
            .collect();
        let xtx_eq_inv = qr.xtx_pinv()?;
        let mut xtx_c_inv = Mat::from_fn(p_dim, p_dim, |i, j| {
            (xtx_eq_inv[(i, j)] * nf) / (sc[i] * sc[j])
        });
        symmetrize(&mut xtx_c_inv);
        let m0_act = mat_vec_mul(x_act.as_ref(), &beta0)?;
        Ok((m0_act, xtx_c_inv))
    };

    // Propensity score P(D=1 | X, S_{g,t}) via so_reg::LogitModel.
    let fit_pscore = || -> SoResult<(Vec<f64>, Mat<f64>)> {
        let cfg0 = DiscreteConfig::default();
        let fit = match LogitModel::fit(x_act.as_ref(), &d_act, &cfg0, None) {
            Ok(f) => f,
            Err(_) => {
                let cfg_reg = DiscreteConfig {
                    ridge: 1e-4,
                    ..DiscreteConfig::default()
                };
                LogitModel::fit(x_act.as_ref(), &d_act, &cfg_reg, None)?
            }
        };
        let raw_p = fit.predict_proba(x_act.as_ref())?;
        let p_hat: Vec<f64> = raw_p
            .into_iter()
            .map(|p| p.clamp(config.pscore_trim, 1.0 - config.pscore_trim))
            .collect();
        // Scaled Fisher information H_ps = (1 / N) sum_{S} p(1-p) X X'.
        let mut h_ps = Mat::<f64>::zeros(p_dim, p_dim);
        for (r, &pr) in p_hat.iter().enumerate() {
            let wt = pr * (1.0 - pr) / nf;
            for j in 0..p_dim {
                let xrj = wt * x_act[(r, j)];
                for i in j..p_dim {
                    let prod = x_act[(r, i)] * xrj;
                    h_ps[(i, j)] += prod;
                    if i != j {
                        h_ps[(j, i)] += prod;
                    }
                }
            }
        }
        let h_ps_inv = invert_symmetric(h_ps.as_ref())?;
        Ok((p_hat, h_ps_inv))
    };

    let p_d = d_ind.iter().sum::<f64>() / nf;
    if p_d <= 0.0 {
        return Err(SoError::InsufficientObservations {
            context: "CallawaySantAnna treated units".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    match config.method {
        DidEstMethod::OutcomeRegression => {
            let (m0_act, gram_c_inv) = fit_or()?;
            let mut att_num = 0.0_f64;
            let mut m_x_tr = vec![0.0_f64; p_dim];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if d_ind[u] > 0.5 {
                    let w1 = 1.0 / p_d;
                    att_num += w1 * (dy[u] - m0_act[r]);
                    for (j, slot) in m_x_tr.iter_mut().enumerate() {
                        *slot += w1 * x_act[(r, j)];
                    }
                }
            }
            let att = att_num / nf;
            for slot in &mut m_x_tr {
                *slot /= nf;
            }
            let alpha_or = mat_vec_mul(gram_c_inv.as_ref(), &m_x_tr)?;

            let mut psi = vec![0.0_f64; n];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                let resid = dy[u] - m0_act[r];
                let mut val = 0.0_f64;
                if d_ind[u] > 0.5 {
                    val += (1.0 / p_d) * (resid - att);
                }
                if c_ind[u] > 0.5 {
                    let mut ax = 0.0_f64;
                    for (j, &aj) in alpha_or.iter().enumerate() {
                        ax += aj * x_act[(r, j)];
                    }
                    val -= ax * resid;
                }
                psi[u] = val;
            }
            Ok((att, psi))
        }
        DidEstMethod::IpWeighting => {
            let (p_hat, h_ps_inv) = fit_pscore()?;
            let mut w0_raw_sum = 0.0_f64;
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if c_ind[u] > 0.5 {
                    w0_raw_sum += p_hat[r] / (1.0 - p_hat[r]);
                }
            }
            let w0_norm = w0_raw_sum / nf;
            if w0_norm <= 1e-15 {
                return Err(SoError::NumericalInstability(
                    "CallawaySantAnna IPW control weight sum collapsed to zero".to_owned(),
                ));
            }

            let mut mean1 = 0.0_f64;
            let mut mean0 = 0.0_f64;
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if d_ind[u] > 0.5 {
                    mean1 += (1.0 / p_d) * dy[u];
                } else {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    mean0 += w0 * dy[u];
                }
            }
            mean1 /= nf;
            mean0 /= nf;
            let att = mean1 - mean0;

            let mut m_ps = vec![0.0_f64; p_dim];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if c_ind[u] > 0.5 {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    let factor = w0 * (dy[u] - mean0) / nf;
                    for (j, slot) in m_ps.iter_mut().enumerate() {
                        *slot += factor * x_act[(r, j)];
                    }
                }
            }
            let gamma_ps = mat_vec_mul(h_ps_inv.as_ref(), &m_ps)?;

            let mut psi = vec![0.0_f64; n];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                let main = if d_ind[u] > 0.5 {
                    (1.0 / p_d) * (dy[u] - mean1)
                } else {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    -w0 * (dy[u] - mean0)
                };
                let mut gx = 0.0_f64;
                for (j, &gj) in gamma_ps.iter().enumerate() {
                    gx += gj * x_act[(r, j)];
                }
                let ps_corr = gx * (d_ind[u] - p_hat[r]);
                psi[u] = main - ps_corr;
            }
            Ok((att, psi))
        }
        DidEstMethod::DoublyRobust => {
            let (m0_act, gram_c_inv) = fit_or()?;
            let (p_hat, h_ps_inv) = fit_pscore()?;

            let mut w0_raw_sum = 0.0_f64;
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if c_ind[u] > 0.5 {
                    w0_raw_sum += p_hat[r] / (1.0 - p_hat[r]);
                }
            }
            let w0_norm = w0_raw_sum / nf;
            if w0_norm <= 1e-15 {
                return Err(SoError::NumericalInstability(
                    "CallawaySantAnna DR control weight sum collapsed to zero".to_owned(),
                ));
            }

            let mut mean_r1 = 0.0_f64;
            let mut mean_r0 = 0.0_f64;
            let mut m_or = vec![0.0_f64; p_dim];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                let res = dy[u] - m0_act[r];
                if d_ind[u] > 0.5 {
                    let w1 = 1.0 / p_d;
                    mean_r1 += w1 * res;
                    for (j, slot) in m_or.iter_mut().enumerate() {
                        *slot += w1 * x_act[(r, j)] / nf;
                    }
                } else {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    mean_r0 += w0 * res;
                    for (j, slot) in m_or.iter_mut().enumerate() {
                        *slot -= w0 * x_act[(r, j)] / nf;
                    }
                }
            }
            mean_r1 /= nf;
            mean_r0 /= nf;
            let att = mean_r1 - mean_r0;

            let mut m_ps = vec![0.0_f64; p_dim];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                if c_ind[u] > 0.5 {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    let res = dy[u] - m0_act[r];
                    let factor = w0 * (res - mean_r0) / nf;
                    for (j, slot) in m_ps.iter_mut().enumerate() {
                        *slot += factor * x_act[(r, j)];
                    }
                }
            }
            let alpha_or = mat_vec_mul(gram_c_inv.as_ref(), &m_or)?;
            let gamma_ps = mat_vec_mul(h_ps_inv.as_ref(), &m_ps)?;

            let mut psi = vec![0.0_f64; n];
            for (r, &(u, _)) in active_units.iter().enumerate() {
                let res = dy[u] - m0_act[r];
                let mut val = if d_ind[u] > 0.5 {
                    (1.0 / p_d) * (res - mean_r1)
                } else {
                    let w0 = (p_hat[r] / (1.0 - p_hat[r])) / w0_norm;
                    -w0 * (res - mean_r0)
                };
                if c_ind[u] > 0.5 {
                    let mut ax = 0.0_f64;
                    for (j, &aj) in alpha_or.iter().enumerate() {
                        ax += aj * x_act[(r, j)];
                    }
                    val -= ax * res;
                }
                let mut gx = 0.0_f64;
                for (j, &gj) in gamma_ps.iter().enumerate() {
                    gx += gj * x_act[(r, j)];
                }
                val -= gx * (d_ind[u] - p_hat[r]);
                psi[u] = val;
            }
            Ok((att, psi))
        }
    }
}

/// Deterministic Rayon-parallel Mammen multiplier bootstrap for simultaneous sup-t critical value.
fn multiplier_bootstrap_crit(
    inf_func: MatRef<'_, f64>,
    std_errors: &[f64],
    n_boot: usize,
    seed: u64,
    alpha: f64,
) -> SoResult<f64> {
    let n = inf_func.nrows();
    let m = inf_func.ncols();
    let nf = n as f64;
    let sqrt5 = 5.0_f64.sqrt();
    let k_lo = 0.5 * (1.0 - sqrt5);
    let k_hi = 0.5 * (1.0 + sqrt5);
    let p_lo = 0.5 * (sqrt5 + 1.0) / sqrt5;

    let streams = SoRng::seed(seed).split_streams(n_boot);
    let sup_ts: Vec<f64> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(if rng.next_f64() < p_lo { k_lo } else { k_hi });
            }
            let mut max_t = 0.0_f64;
            for (c, &se) in std_errors.iter().enumerate().take(m) {
                if se <= 1e-15 {
                    continue;
                }
                let mut s = 0.0_f64;
                for (i, &vi) in v.iter().enumerate() {
                    s += vi * inf_func[(i, c)];
                }
                let t_val = (s / nf).abs() / se;
                if t_val > max_t {
                    max_t = t_val;
                }
            }
            max_t
        })
        .collect();

    quantile_type7(&sup_ts, 1.0 - alpha)
}

// ============================================================================
// 2. Sun & Abraham (2021) Interaction-Weighted Estimator
// ============================================================================

/// Configuration for [`SunAbraham`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SunAbrahamConfig {
    /// Omitted reference event time (default `-1`).
    pub ref_period: isize,
    /// Cluster standard errors at the unit level (default `true`).
    pub cluster_by_unit: bool,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for SunAbrahamConfig {
    fn default() -> Self {
        Self {
            ref_period: -1,
            cluster_by_unit: true,
            alpha: 0.05,
        }
    }
}

/// Single event-time estimate inside [`SunAbrahamFit`], [`BorusyakFit`], or [`EventStudyFit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventTimeEstimate {
    /// Relative event time $e = t - g$.
    pub event_time: isize,
    /// Estimated ATT at event time $e$.
    pub estimate: f64,
    /// Standard error.
    pub std_error: f64,
    /// Test statistic ($t$ or $z$).
    pub statistic: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Confidence interval.
    pub conf_int: ConfInt,
}

/// Fitted Sun & Abraham (2021) Interaction-Weighted estimator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SunAbrahamFit {
    /// Cohort-share weighted dynamic event-study estimates $\widehat{\mathrm{ATT}}_{\text{SA}}(e)$.
    pub estimates: Vec<EventTimeEstimate>,
    /// Covariance matrix across the aggregated event-time estimates (`estimates.len() x estimates.len()`).
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Overall post-treatment average ATT across $e \ge 0$.
    pub overall_att: f64,
    /// Standard error of `overall_att`.
    pub overall_se: f64,
    /// Two-sided p-value of `overall_att`.
    pub overall_p_value: f64,
    /// Joint pre-trend Wald $F$-test of $H_0: \mathrm{ATT}(e) = 0 \; \forall e < 0, e \neq e_{\text{ref}}$.
    pub pretrend_test: Option<HypothesisTest>,
    /// Omitted reference period $e_{\text{ref}}$.
    pub ref_period: isize,
    /// Number of active observations in the saturated regression.
    pub n_obs: usize,
}

/// Sun & Abraham (2021) Interaction-Weighted staggered DiD estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct SunAbraham;

impl SunAbraham {
    /// Fit the Sun & Abraham (2021) cohort-interacted two-way FE estimator with exact
    /// cohort-share weighting and clustered Delta-method inference.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid panel dimensions or insufficient cohorts/controls.
    pub fn fit(
        y: &[f64],
        unit_id: &[usize],
        time_id: &[usize],
        first_treat: &[Option<usize>],
        config: &SunAbrahamConfig,
    ) -> SoResult<SunAbrahamFit> {
        validate_alpha(config.alpha)?;
        let n = y.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "SunAbraham::fit".to_owned(),
                required: 4,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;
        if unit_id.len() != n || time_id.len() != n || first_treat.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "SunAbraham panel identifiers".to_owned(),
                expected: n,
                actual: unit_id.len().min(time_id.len()).min(first_treat.len()),
            });
        }

        let unique_times: Vec<usize> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let time_to_idx: BTreeMap<usize, usize> = unique_times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let has_never_treated = first_treat.iter().any(Option::is_none);
        let last_cohort = first_treat.iter().flatten().copied().max();

        // Filter rows if no never-treated exist: use last-treated cohort strictly before it adopts.
        let mut kept = Vec::with_capacity(n);
        for (i, &t) in time_id.iter().enumerate() {
            if !has_never_treated
                && let Some(g_last) = last_cohort
                && t >= g_last
            {
                continue;
            }
            kept.push(i);
        }
        let n_kept = kept.len();
        if n_kept < 4 {
            return Err(SoError::InsufficientObservations {
                context: "SunAbraham active observations".to_owned(),
                required: 4,
                actual: n_kept,
            });
        }

        // Identify all (g, e) interaction cells for treated cohorts (excluding control cohort & ref_period).
        let mut cell_counts: BTreeMap<(usize, isize), usize> = BTreeMap::new();
        for &row in &kept {
            if let Some(g) = first_treat[row] {
                if !has_never_treated && Some(g) == last_cohort {
                    continue;
                }
                if let Some(&g_idx) = time_to_idx.get(&g) {
                    let t_idx = time_to_idx[&time_id[row]];
                    let e = (t_idx as isize) - (g_idx as isize);
                    if e != config.ref_period {
                        *cell_counts.entry((g, e)).or_insert(0) += 1;
                    }
                }
            }
        }
        if cell_counts.is_empty() {
            return Err(SoError::InvalidInput(
                "SunAbraham: no treated (cohort, event_time) interaction indicators found"
                    .to_owned(),
            ));
        }

        let pairs: Vec<(usize, isize)> = cell_counts.keys().copied().collect();
        let pair_to_col: BTreeMap<(usize, isize), usize> =
            pairs.iter().enumerate().map(|(c, &ge)| (ge, c)).collect();
        let p_int = pairs.len();

        let mut y_sub = Vec::with_capacity(n_kept);
        let mut u_sub = Vec::with_capacity(n_kept);
        let mut t_sub = Vec::with_capacity(n_kept);
        let mut x_int = Mat::<f64>::zeros(n_kept, p_int);

        for (r, &row) in kept.iter().enumerate() {
            y_sub.push(y[row]);
            u_sub.push(unit_id[row]);
            t_sub.push(time_id[row]);
            if let Some(g) = first_treat[row] {
                if !has_never_treated && Some(g) == last_cohort {
                    continue;
                }
                if let Some(&g_idx) = time_to_idx.get(&g) {
                    let t_idx = time_to_idx[&time_id[row]];
                    let e = (t_idx as isize) - (g_idx as isize);
                    if let Some(&col) = pair_to_col.get(&(g, e)) {
                        x_int[(r, col)] = 1.0;
                    }
                }
            }
        }

        let fe_cfg = FeOlsConfig {
            vcov: if config.cluster_by_unit {
                PanelVcovSpec::OneWayCluster {
                    clusters: u_sub.clone(),
                    small_sample_correction: true,
                }
            } else {
                PanelVcovSpec::HC1
            },
            alpha: config.alpha,
            ..FeOlsConfig::default()
        };
        let fe_fit = FeOlsModel::fit(&y_sub, x_int.as_ref(), &[&u_sub, &t_sub], &fe_cfg)?;

        // Build cohort-share aggregation matrix W (n_events x p_int).
        let event_times: Vec<isize> = pairs
            .iter()
            .map(|&(_, e)| e)
            .collect::<BTreeSet<isize>>()
            .into_iter()
            .collect();
        let n_events = event_times.len();
        let mut w_mat = Mat::<f64>::zeros(n_events, p_int);

        for (e_row, &e) in event_times.iter().enumerate() {
            let mut total_e = 0.0_f64;
            for &(g, ev) in &pairs {
                if ev == e {
                    total_e += cell_counts[&(g, ev)] as f64;
                }
            }
            for (c, &(g, ev)) in pairs.iter().enumerate() {
                if ev == e && total_e > 0.0 {
                    w_mat[(e_row, c)] = (cell_counts[&(g, ev)] as f64) / total_e;
                }
            }
        }

        let agg_beta = mat_vec_mul(w_mat.as_ref(), &fe_fit.coefficients)?;
        let wv = mat_mul(w_mat.as_ref(), fe_fit.vcov.as_ref())?;
        let mut agg_vcov = mat_mul_t(wv.as_ref(), w_mat.as_ref())?;
        symmetrize(&mut agg_vcov);

        let level = 1.0 - config.alpha;
        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let mut estimates = Vec::with_capacity(n_events);
        let mut pre_indices = Vec::new();
        let mut post_indices = Vec::new();

        for (idx, &e) in event_times.iter().enumerate() {
            let est = agg_beta[idx];
            let se = agg_vcov[(idx, idx)].max(0.0).sqrt();
            let stat = if se > 0.0 { est / se } else { 0.0 };
            let p_val = normal_two_sided_p(stat);
            let ci = ConfInt::new(est - z_crit * se, est + z_crit * se, level)?;
            if e < 0 {
                pre_indices.push(idx);
            } else {
                post_indices.push(idx);
            }
            estimates.push(EventTimeEstimate {
                event_time: e,
                estimate: est,
                std_error: se,
                statistic: stat,
                p_value: p_val,
                conf_int: ci,
            });
        }

        let (overall_att, overall_se, overall_p_value) = if post_indices.is_empty() {
            (0.0, 0.0, 1.0)
        } else {
            let mut w_post = vec![0.0_f64; n_events];
            let wt = 1.0 / (post_indices.len() as f64);
            for &idx in &post_indices {
                w_post[idx] = wt;
            }
            let att: f64 = w_post
                .iter()
                .zip(agg_beta.iter())
                .map(|(&w, &b)| w * b)
                .sum();
            let se = quad_form(&w_post, agg_vcov.as_ref()).max(0.0).sqrt();
            let p = normal_two_sided_p(if se > 0.0 { att / se } else { 0.0 });
            (att, se, p)
        };

        let pretrend_test = if !pre_indices.is_empty() {
            let mut r_pre = Mat::<f64>::zeros(pre_indices.len(), n_events);
            for (r, &idx) in pre_indices.iter().enumerate() {
                r_pre[(r, idx)] = 1.0;
            }
            let q_pre = vec![0.0_f64; pre_indices.len()];
            wald_linear_test(
                &agg_beta,
                agg_vcov.as_ref(),
                r_pre.as_ref(),
                &q_pre,
                Some(fe_fit.df_t),
            )
            .ok()
        } else {
            None
        };

        Ok(SunAbrahamFit {
            estimates,
            vcov: agg_vcov,
            overall_att,
            overall_se,
            overall_p_value,
            pretrend_test,
            ref_period: config.ref_period,
            n_obs: fe_fit.n_obs,
        })
    }
}

// ============================================================================
// 3. Borusyak, Jaravel & Spiess (2024) Imputation DiD Estimator
// ============================================================================

/// Configuration for [`BorusyakImputation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BorusyakConfig {
    /// Relative tolerance for untreated 2-way FE HDFE and variance-weight CG solves (default `1e-10`).
    pub hdfe_tol: f64,
    /// Maximum CG iterations (default `10_000`).
    pub hdfe_max_iter: usize,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for BorusyakConfig {
    fn default() -> Self {
        Self {
            hdfe_tol: 1e-10,
            hdfe_max_iter: 10_000,
            alpha: 0.05,
        }
    }
}

/// Fitted Borusyak–Jaravel–Spiess (2024) imputation DiD result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BorusyakFit {
    /// Overall imputed average treatment effect on the treated $\hat{\tau}$.
    pub overall_att: f64,
    /// Exact BJS (2024) conservative standard error for `overall_att`.
    pub overall_se: f64,
    /// Asymptotic $z$-statistic for `overall_att`.
    pub overall_z: f64,
    /// Two-sided p-value for `overall_att`.
    pub overall_p_value: f64,
    /// Confidence interval for `overall_att`.
    pub overall_ci: ConfInt,
    /// Dynamic post-treatment event-study imputation estimates $\hat{\tau}(e)$ for $e \ge 0$.
    pub dynamic_estimates: Vec<EventTimeEstimate>,
    /// Number of untreated observations $|\Omega_0|$ used to fit unit & time FEs.
    pub n_untreated: usize,
    /// Number of identified treated observations $|\Omega_1^{\text{id}}|$.
    pub n_treated_identified: usize,
    /// Number of treated observations excluded because $(i, t)$ lay outside any single connected
    /// component of the untreated bipartite graph.
    pub n_treated_unidentified: usize,
}

/// Borusyak, Jaravel & Spiess (2024) untreated-only 2-way FE imputation DiD estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct BorusyakImputation;

impl BorusyakImputation {
    /// Fit the BJS (2024) imputation DiD estimator with exact untreated HDFE absorption and
    /// Theorem-3 conservative variance estimation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, no untreated observations, or no identified treated cells.
    pub fn fit(
        y: &[f64],
        unit_id: &[usize],
        time_id: &[usize],
        first_treat: &[Option<usize>],
        config: &BorusyakConfig,
    ) -> SoResult<BorusyakFit> {
        validate_alpha(config.alpha)?;
        validate_positive("BorusyakConfig::hdfe_tol", config.hdfe_tol)?;
        let n = y.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "BorusyakImputation::fit".to_owned(),
                required: 4,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;
        if unit_id.len() != n || time_id.len() != n || first_treat.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "BorusyakImputation panel identifiers".to_owned(),
                expected: n,
                actual: unit_id.len().min(time_id.len()).min(first_treat.len()),
            });
        }

        let unique_times: Vec<usize> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let time_to_idx: BTreeMap<usize, usize> = unique_times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        // Partition into untreated Omega_0 and treated Omega_1.
        let mut untreated_rows = Vec::new();
        let mut treated_rows = Vec::new();
        for (i, (&t, &ft)) in time_id.iter().zip(first_treat.iter()).enumerate() {
            let is_treated = ft.is_some_and(|g| t >= g);
            if is_treated {
                treated_rows.push(i);
            } else {
                untreated_rows.push(i);
            }
        }
        if untreated_rows.len() < 2 {
            return Err(SoError::InsufficientObservations {
                context: "BorusyakImputation untreated observations".to_owned(),
                required: 2,
                actual: untreated_rows.len(),
            });
        }
        if treated_rows.is_empty() {
            return Err(SoError::InsufficientObservations {
                context: "BorusyakImputation treated observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        let n0 = untreated_rows.len();
        let y0: Vec<f64> = untreated_rows.iter().map(|&r| y[r]).collect();
        let u0_raw: Vec<usize> = untreated_rows.iter().map(|&r| unit_id[r]).collect();
        let t0_raw: Vec<usize> = untreated_rows.iter().map(|&r| time_id[r]).collect();

        // Compact unit and time indices present in Omega_0.
        let mut u0_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut u0_compact = Vec::with_capacity(n0);
        for &u in &u0_raw {
            let next = u0_map.len();
            let id = *u0_map.entry(u).or_insert(next);
            u0_compact.push(id);
        }
        let mut t0_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut t0_compact = Vec::with_capacity(n0);
        for &t in &t0_raw {
            let next = t0_map.len();
            let id = *t0_map.entry(t).or_insert(next);
            t0_compact.push(id);
        }
        let n_u0 = u0_map.len();
        let n_t0 = t0_map.len();

        // Fit untreated 2-way FE via so_linalg::HdfeSpec without dropping singletons.
        let hdfe_out = HdfeSpec::new(&[&u0_compact, &t0_compact])?
            .with_drop_singletons(false)
            .with_tol(config.hdfe_tol)?
            .with_max_iter(config.hdfe_max_iter)?
            .demean_columns(&[&y0])?;
        let eps0 = &hdfe_out.demeaned[0];
        let f0: Vec<f64> = y0
            .iter()
            .zip(eps0.iter())
            .map(|(&yi, &ei)| yi - ei)
            .collect();

        // Recover exact (alpha_i, lambda_t) and connected component IDs via O(|Omega_0|) BFS.
        let (alpha_hat, lambda_hat, u_comp, t_comp) =
            recover_bipartite_fe(&u0_compact, n_u0, &t0_compact, n_t0, &f0);

        // Identify treated cells where unit & time belong to the SAME connected component of Omega_0.
        struct TreatedCell {
            u_compact: usize,
            t_compact: usize,
            unit_raw: usize,
            cohort: usize,
            time_raw: usize,
            event_time: isize,
            tau_hat: f64,
        }

        let mut identified = Vec::new();
        let mut n_unidentified = 0usize;
        for &row in &treated_rows {
            let u_raw = unit_id[row];
            let t_raw = time_id[row];
            let Some(&uc) = u0_map.get(&u_raw) else {
                n_unidentified += 1;
                continue;
            };
            let Some(&tc) = t0_map.get(&t_raw) else {
                n_unidentified += 1;
                continue;
            };
            if u_comp[uc] != t_comp[tc] {
                n_unidentified += 1;
                continue;
            }
            let y0_hat = alpha_hat[uc] + lambda_hat[tc];
            let tau_hat = y[row] - y0_hat;
            let g = first_treat[row].unwrap_or(t_raw);
            let event_time = match (time_to_idx.get(&t_raw), time_to_idx.get(&g)) {
                (Some(&ti), Some(&gi)) => (ti as isize) - (gi as isize),
                _ => 0,
            };
            identified.push(TreatedCell {
                u_compact: uc,
                t_compact: tc,
                unit_raw: u_raw,
                cohort: g,
                time_raw: t_raw,
                event_time,
                tau_hat,
            });
        }

        let n1 = identified.len();
        if n1 == 0 {
            return Err(SoError::InsufficientObservations {
                context: "BorusyakImputation identified treated observations".to_owned(),
                required: 1,
                actual: 0,
            });
        }

        // Compute conservative treated residuals tau_tilde_{it} = tau_hat_{it} - bar_tau_{g,t}
        // (falling back to overall mean for singleton (g, t) cells, per BJS 2024 eq. 9).
        let overall_att = identified.iter().map(|c| c.tau_hat).sum::<f64>() / (n1 as f64);
        let mut gt_sums: BTreeMap<(usize, usize), (f64, usize)> = BTreeMap::new();
        for c in &identified {
            let entry = gt_sums.entry((c.cohort, c.time_raw)).or_insert((0.0, 0));
            entry.0 += c.tau_hat;
            entry.1 += 1;
        }
        let treated_eps: Vec<f64> = identified
            .iter()
            .map(|c| {
                let (s, cnt) = gt_sums[&(c.cohort, c.time_raw)];
                if cnt >= 2 {
                    c.tau_hat - s / (cnt as f64)
                } else {
                    c.tau_hat - overall_att
                }
            })
            .collect();

        // Helper computing BJS Theorem-3 conservative SE for arbitrary treated weights w1.
        let bjs_se_for_weights = |w1: &[f64]| -> f64 {
            let mut b_u = vec![0.0_f64; n_u0];
            let mut b_t = vec![0.0_f64; n_t0];
            for (c, &wi) in identified.iter().zip(w1.iter()) {
                b_u[c.u_compact] -= wi;
                b_t[c.t_compact] -= wi;
            }
            let (gamma_u, eta_t) = solve_bipartite_laplacian_cg(
                &u0_compact,
                &t0_compact,
                &b_u,
                &b_t,
                config.hdfe_tol,
                config.hdfe_max_iter,
            );
            // Unit-clustered variance sum_i (sum_{t in Omega_1} w_{it} tilde_eps_{it} + sum_{t in Omega_0} v_{it} eps_{it})^2.
            let mut unit_score: BTreeMap<usize, f64> = BTreeMap::new();
            for ((c, &wi), &te) in identified.iter().zip(w1.iter()).zip(treated_eps.iter()) {
                *unit_score.entry(c.unit_raw).or_insert(0.0) += wi * te;
            }
            for r in 0..n0 {
                let v_r = gamma_u[u0_compact[r]] + eta_t[t0_compact[r]];
                *unit_score.entry(u0_raw[r]).or_insert(0.0) += v_r * eps0[r];
            }
            let var: f64 = unit_score.values().map(|&s| s * s).sum();
            var.max(0.0).sqrt()
        };

        let w_all = vec![1.0 / (n1 as f64); n1];
        let overall_se = bjs_se_for_weights(&w_all);
        let overall_z = if overall_se > 0.0 {
            overall_att / overall_se
        } else {
            0.0
        };
        let overall_p_value = normal_two_sided_p(overall_z);
        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let level = 1.0 - config.alpha;
        let overall_ci = ConfInt::new(
            overall_att - z_crit * overall_se,
            overall_att + z_crit * overall_se,
            level,
        )?;

        // Dynamic post-treatment event-study estimates for each e >= 0.
        let mut by_event: BTreeMap<isize, Vec<usize>> = BTreeMap::new();
        for (idx, c) in identified.iter().enumerate() {
            if c.event_time >= 0 {
                by_event.entry(c.event_time).or_default().push(idx);
            }
        }
        let mut dynamic_estimates = Vec::with_capacity(by_event.len());
        for (e, idxs) in by_event {
            let wt = 1.0 / (idxs.len() as f64);
            let est: f64 = idxs.iter().map(|&i| wt * identified[i].tau_hat).sum();
            let mut w_e = vec![0.0_f64; n1];
            for &i in &idxs {
                w_e[i] = wt;
            }
            let se = bjs_se_for_weights(&w_e);
            let z = if se > 0.0 { est / se } else { 0.0 };
            let p_val = normal_two_sided_p(z);
            let ci = ConfInt::new(est - z_crit * se, est + z_crit * se, level)?;
            dynamic_estimates.push(EventTimeEstimate {
                event_time: e,
                estimate: est,
                std_error: se,
                statistic: z,
                p_value: p_val,
                conf_int: ci,
            });
        }

        Ok(BorusyakFit {
            overall_att,
            overall_se,
            overall_z,
            overall_p_value,
            overall_ci,
            dynamic_estimates,
            n_untreated: n0,
            n_treated_identified: n1,
            n_treated_unidentified: n_unidentified,
        })
    }
}

/// Exact $O(|\Omega_0|)$ spanning-tree BFS decomposition of fitted 2-way FE sums
/// $f_{ut} = \alpha_u + \lambda_t$ per connected component of the untreated bipartite graph.
fn recover_bipartite_fe(
    u_ids: &[usize],
    n_u: usize,
    t_ids: &[usize],
    n_t: usize,
    f_vals: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<usize>, Vec<usize>) {
    let mut adj_u: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_u];
    let mut adj_t: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_t];
    for ((&u, &t), &f) in u_ids.iter().zip(t_ids.iter()).zip(f_vals.iter()) {
        adj_u[u].push((t, f));
        adj_t[t].push((u, f));
    }

    let mut alpha = vec![0.0_f64; n_u];
    let mut lambda = vec![0.0_f64; n_t];
    let mut u_comp = vec![usize::MAX; n_u];
    let mut t_comp = vec![usize::MAX; n_t];
    let mut comp_id = 0usize;
    let mut queue: VecDeque<(bool, usize)> = VecDeque::new();

    for t_start in 0..n_t {
        if t_comp[t_start] != usize::MAX {
            continue;
        }
        t_comp[t_start] = comp_id;
        lambda[t_start] = 0.0;
        queue.push_back((false, t_start));

        while let Some((is_u, node)) = queue.pop_front() {
            if is_u {
                let au = alpha[node];
                for &(t_nb, f_val) in &adj_u[node] {
                    if t_comp[t_nb] == usize::MAX {
                        t_comp[t_nb] = comp_id;
                        lambda[t_nb] = f_val - au;
                        queue.push_back((false, t_nb));
                    }
                }
            } else {
                let lt = lambda[node];
                for &(u_nb, f_val) in &adj_t[node] {
                    if u_comp[u_nb] == usize::MAX {
                        u_comp[u_nb] = comp_id;
                        alpha[u_nb] = f_val - lt;
                        queue.push_back((true, u_nb));
                    }
                }
            }
        }
        comp_id += 1;
    }

    (alpha, lambda, u_comp, t_comp)
}

/// Matrix-free Conjugate Gradient solver for the bipartite normal system
/// $D_0^\top D_0 (\gamma, \eta) = (b_u, b_t)$ yielding exact minimum-norm BJS untreated weights.
fn solve_bipartite_laplacian_cg(
    u_ids: &[usize],
    t_ids: &[usize],
    b_u: &[f64],
    b_t: &[f64],
    tol: f64,
    max_iter: usize,
) -> (Vec<f64>, Vec<f64>) {
    let nu = b_u.len();
    let nt = b_t.len();
    let mut x_u = vec![0.0_f64; nu];
    let mut x_t = vec![0.0_f64; nt];
    let mut r_u = b_u.to_vec();
    let mut r_t = b_t.to_vec();
    let mut p_u = r_u.clone();
    let mut p_t = r_t.clone();

    let dot_pair = |au: &[f64], at: &[f64], bu: &[f64], bt: &[f64]| -> f64 {
        let su: f64 = au.iter().zip(bu.iter()).map(|(&a, &b)| a * b).sum();
        let st: f64 = at.iter().zip(bt.iter()).map(|(&a, &b)| a * b).sum();
        su + st
    };

    let b_norm = dot_pair(b_u, b_t, b_u, b_t).sqrt();
    if b_norm <= 1e-30 {
        return (x_u, x_t);
    }
    let target = (tol * b_norm).max(1e-14);
    let mut rs_old = dot_pair(&r_u, &r_t, &r_u, &r_t);
    let mut ap_u = vec![0.0_f64; nu];
    let mut ap_t = vec![0.0_f64; nt];

    for _ in 0..max_iter.min(nu + nt + 50) {
        if rs_old.sqrt() <= target {
            break;
        }
        ap_u.fill(0.0);
        ap_t.fill(0.0);
        for (&u, &t) in u_ids.iter().zip(t_ids.iter()) {
            let s = p_u[u] + p_t[t];
            ap_u[u] += s;
            ap_t[t] += s;
        }
        let p_ap = dot_pair(&p_u, &p_t, &ap_u, &ap_t);
        if p_ap <= 1e-30 {
            break;
        }
        let step = rs_old / p_ap;
        for (xi, &pi) in x_u.iter_mut().zip(p_u.iter()) {
            *xi += step * pi;
        }
        for (xi, &pi) in x_t.iter_mut().zip(p_t.iter()) {
            *xi += step * pi;
        }
        for (ri, &api) in r_u.iter_mut().zip(ap_u.iter()) {
            *ri -= step * api;
        }
        for (ri, &api) in r_t.iter_mut().zip(ap_t.iter()) {
            *ri -= step * api;
        }
        let rs_new = dot_pair(&r_u, &r_t, &r_u, &r_t);
        if rs_new.sqrt() <= target {
            break;
        }
        let beta = rs_new / rs_old;
        for (pi, &ri) in p_u.iter_mut().zip(r_u.iter()) {
            *pi = ri + beta * *pi;
        }
        for (pi, &ri) in p_t.iter_mut().zip(r_t.iter()) {
            *pi = ri + beta * *pi;
        }
        rs_old = rs_new;
    }

    (x_u, x_t)
}

// ============================================================================
// 4. Canonical TWFE Event Study (`EventStudy`)
// ============================================================================

/// Configuration for [`EventStudy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventStudyConfig {
    /// Omitted reference relative period (default `-1`).
    pub ref_period: isize,
    /// Optional minimum event-time endpoint (earlier leads are binned into `min_event`).
    pub min_event: Option<isize>,
    /// Optional maximum event-time endpoint (later lags are binned into `max_event`).
    pub max_event: Option<isize>,
    /// Cluster standard errors at the unit level (default `true`).
    pub cluster_by_unit: bool,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for EventStudyConfig {
    fn default() -> Self {
        Self {
            ref_period: -1,
            min_event: None,
            max_event: None,
            cluster_by_unit: true,
            alpha: 0.05,
        }
    }
}

/// Fitted TWFE dynamic event-study result returned by [`EventStudy::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventStudyFit {
    /// Dynamic event-time estimates ordered by `event_time` (omitting `ref_period`).
    pub estimates: Vec<EventTimeEstimate>,
    /// Covariance matrix across the estimated event-time coefficients.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Joint pre-trend Wald $F$-test testing $H_0: \beta_e = 0 \; \forall e < 0, e \neq e_{\text{ref}}$.
    pub pretrend_test: Option<HypothesisTest>,
    /// Omitted reference period $e_{\text{ref}}$.
    pub ref_period: isize,
    /// Number of active observations.
    pub n_obs: usize,
    /// Number of pre-treatment event-time coefficients ($e < 0$).
    pub n_pre: usize,
}

/// Canonical two-way fixed-effects dynamic event study estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct EventStudy;

impl EventStudy {
    /// Fit a TWFE dynamic event study normalized to `config.ref_period` (default `-1`)
    /// with a joint pre-trend Wald $F$-test.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs or if no non-reference event-time indicators exist.
    pub fn fit(
        y: &[f64],
        unit_id: &[usize],
        time_id: &[usize],
        first_treat: &[Option<usize>],
        config: &EventStudyConfig,
    ) -> SoResult<EventStudyFit> {
        validate_alpha(config.alpha)?;
        let n = y.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "EventStudy::fit".to_owned(),
                required: 4,
                actual: 0,
            });
        }
        validate_finite_slice("y", y)?;
        if unit_id.len() != n || time_id.len() != n || first_treat.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "EventStudy panel identifiers".to_owned(),
                expected: n,
                actual: unit_id.len().min(time_id.len()).min(first_treat.len()),
            });
        }

        let unique_times: Vec<usize> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let time_to_idx: BTreeMap<usize, usize> = unique_times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut row_events: Vec<Option<isize>> = Vec::with_capacity(n);
        let mut event_set: BTreeSet<isize> = BTreeSet::new();
        for (&t, &ft) in time_id.iter().zip(first_treat.iter()) {
            let ev = ft.and_then(|g| {
                let gi = *time_to_idx.get(&g)?;
                let ti = time_to_idx[&t];
                let mut e = (ti as isize) - (gi as isize);
                if let Some(lo) = config.min_event {
                    e = e.max(lo);
                }
                if let Some(hi) = config.max_event {
                    e = e.min(hi);
                }
                Some(e)
            });
            if let Some(e) = ev
                && e != config.ref_period
            {
                event_set.insert(e);
            }
            row_events.push(ev);
        }

        let event_times: Vec<isize> = event_set.into_iter().collect();
        let p = event_times.len();
        if p == 0 {
            return Err(SoError::InvalidInput(
                "EventStudy: no non-reference event-time indicators found".to_owned(),
            ));
        }
        let ev_to_col: BTreeMap<isize, usize> = event_times
            .iter()
            .enumerate()
            .map(|(c, &e)| (e, c))
            .collect();

        let mut x_ev = Mat::<f64>::zeros(n, p);
        for (i, ev_opt) in row_events.iter().enumerate() {
            if let Some(e) = ev_opt
                && let Some(&c) = ev_to_col.get(e)
            {
                x_ev[(i, c)] = 1.0;
            }
        }

        let fe_cfg = FeOlsConfig {
            vcov: if config.cluster_by_unit {
                PanelVcovSpec::OneWayCluster {
                    clusters: unit_id.to_vec(),
                    small_sample_correction: true,
                }
            } else {
                PanelVcovSpec::HC1
            },
            alpha: config.alpha,
            ..FeOlsConfig::default()
        };
        let fe_fit = FeOlsModel::fit(y, x_ev.as_ref(), &[unit_id, time_id], &fe_cfg)?;

        let mut estimates = Vec::with_capacity(p);
        let mut pre_cols = Vec::new();
        for (c, &e) in event_times.iter().enumerate() {
            if e < 0 {
                pre_cols.push(c);
            }
            estimates.push(EventTimeEstimate {
                event_time: e,
                estimate: fe_fit.coefficients[c],
                std_error: fe_fit.std_errors[c],
                statistic: fe_fit.t_values[c],
                p_value: fe_fit.p_values[c],
                conf_int: fe_fit.conf_int[c],
            });
        }

        let pretrend_test = if !pre_cols.is_empty() {
            let mut r_pre = Mat::<f64>::zeros(pre_cols.len(), p);
            for (r, &c) in pre_cols.iter().enumerate() {
                r_pre[(r, c)] = 1.0;
            }
            let q_pre = vec![0.0_f64; pre_cols.len()];
            fe_fit.wald_test(r_pre.as_ref(), &q_pre).ok()
        } else {
            None
        };

        Ok(EventStudyFit {
            estimates,
            vcov: fe_fit.vcov,
            pretrend_test,
            ref_period: config.ref_period,
            n_obs: fe_fit.n_obs,
            n_pre: pre_cols.len(),
        })
    }
}

// ============================================================================
// 5. Rambachan & Roth (2023) HonestDiD Parallel-Trends Sensitivity
// ============================================================================

/// Restriction class $\Delta$ for [`HonestDidSensitivity`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HonestDidMethod {
    /// Relative-magnitudes restriction $\Delta^{\text{RM}}(\bar{M})$: post-treatment violation
    /// increments are at most $\bar{M}$ times the worst pre-treatment increment.
    RelativeMagnitudes {
        /// Relative magnitude bound $\bar{M} \ge 0$.
        m_bar: f64,
    },
    /// Second-difference smoothness restriction $\Delta^{\text{SD}}(M)$:
    /// $|\delta_{t+1} - 2 \delta_t + \delta_{t-1}| \le M$.
    Smoothness {
        /// Curvature bound $M \ge 0$.
        m: f64,
    },
}

/// Identified set and robust confidence interval returned by [`HonestDidSensitivity::compute`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HonestDidResult {
    /// Point estimate $\hat{\theta} = \ell^\top \hat{\beta}_{\text{post}}$ under exact parallel trends.
    pub point_estimate: f64,
    /// Standard error $\hat{\sigma}_\theta = \sqrt{\ell^\top \hat{V}_{\text{post}} \ell}$.
    pub std_error: f64,
    /// Lower endpoint of the identified set $\theta_{\text{id,lo}} = \hat{\theta} - \bar{b}_{\text{upper}}$.
    pub identified_set_lower: f64,
    /// Upper endpoint of the identified set $\theta_{\text{id,hi}} = \hat{\theta} - \bar{b}_{\text{lower}}$.
    pub identified_set_upper: f64,
    /// Robust $(1 - \alpha)$ confidence interval covering the identified set (Imbens–Manski critical value).
    pub robust_ci: ConfInt,
    /// Breakdown value $M^*$ (or $\bar{M}^*$) at which `robust_ci` first includes `0.0`.
    pub breakdown_m: Option<f64>,
    /// Restriction method evaluated.
    pub method: HonestDidMethod,
}

/// Rambachan & Roth (2023) HonestDiD parallel-trends sensitivity analysis solved via [`so_optim::solve_lp`].
#[derive(Debug, Clone, Copy, Default)]
pub struct HonestDidSensitivity;

impl HonestDidSensitivity {
    /// Compute the sharp identified set and robust $(1 - \alpha)$ confidence interval for target
    /// linear functional $\theta = \ell^\top \tau_{\text{post}}$ given event-study estimates
    /// `beta_hat = [beta_pre..., beta_post...]` (omitting normalized reference period $e = -1$)
    /// and their covariance `vcov`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions, `n_pre == 0`, negative sensitivity parameter,
    /// or LP solver failure.
    pub fn compute(
        beta_hat: &[f64],
        vcov: MatRef<'_, f64>,
        n_pre: usize,
        l_vec: &[f64],
        method: HonestDidMethod,
        alpha: f64,
    ) -> SoResult<HonestDidResult> {
        validate_alpha(alpha)?;
        let k_total = beta_hat.len();
        if n_pre == 0 || n_pre >= k_total {
            return Err(SoError::InvalidInput(format!(
                "HonestDidSensitivity requires 1 <= n_pre < beta_hat.len(), got n_pre={n_pre}, len={k_total}"
            )));
        }
        let n_post = k_total - n_pre;
        if l_vec.len() != n_post {
            return Err(SoError::DimensionMismatch {
                context: "HonestDidSensitivity l_vec".to_owned(),
                expected: n_post,
                actual: l_vec.len(),
            });
        }
        if vcov.nrows() != k_total || vcov.ncols() != k_total {
            return Err(SoError::DimensionMismatch {
                context: "HonestDidSensitivity vcov".to_owned(),
                expected: k_total,
                actual: vcov.nrows(),
            });
        }
        validate_finite_slice("beta_hat", beta_hat)?;
        validate_finite_slice("l_vec", l_vec)?;
        validate_finite_mat("vcov", vcov)?;

        match method {
            HonestDidMethod::RelativeMagnitudes { m_bar } => {
                validate_non_negative("m_bar", m_bar)?;
            }
            HonestDidMethod::Smoothness { m } => {
                validate_non_negative("m", m)?;
            }
        }

        let beta_pre = &beta_hat[..n_pre];
        let beta_post = &beta_hat[n_pre..];
        let point_estimate: f64 = l_vec
            .iter()
            .zip(beta_post.iter())
            .map(|(&l, &b)| l * b)
            .sum();

        let v_post = Mat::from_fn(n_post, n_post, |i, j| vcov[(n_pre + i, n_pre + j)]);
        let std_error = quad_form(l_vec, v_post.as_ref()).max(0.0).sqrt();

        let (id_lo, id_hi, robust_ci) = honest_did_bounds_for_method(
            point_estimate,
            std_error,
            beta_pre,
            l_vec,
            method,
            alpha,
        )?;

        // Compute breakdown value M* where robust CI first contains 0.0.
        let breakdown_m =
            compute_breakdown_m(point_estimate, std_error, beta_pre, l_vec, method, alpha)?;

        Ok(HonestDidResult {
            point_estimate,
            std_error,
            identified_set_lower: id_lo,
            identified_set_upper: id_hi,
            robust_ci,
            breakdown_m,
            method,
        })
    }
}

fn honest_did_bounds_for_method(
    point_estimate: f64,
    std_error: f64,
    beta_pre: &[f64],
    l_vec: &[f64],
    method: HonestDidMethod,
    alpha: f64,
) -> SoResult<(f64, f64, ConfInt)> {
    let (bias_lo, bias_hi) = match method {
        HonestDidMethod::RelativeMagnitudes { m_bar } => solve_rm_bias_lp(beta_pre, l_vec, m_bar)?,
        HonestDidMethod::Smoothness { m } => solve_sd_bias_lp(beta_pre, l_vec, m)?,
    };

    let id_lo = point_estimate - bias_hi;
    let id_hi = point_estimate - bias_lo;
    let id_width = (id_hi - id_lo).max(0.0);

    let level = 1.0 - alpha;
    let c_im = imbens_manski_crit(id_width, std_error, alpha)?;
    let ci_lo = id_lo - c_im * std_error;
    let ci_hi = id_hi + c_im * std_error;
    let robust_ci = ConfInt::new(ci_lo, ci_hi, level)?;
    Ok((id_lo, id_hi, robust_ci))
}

/// Solve $\min/\max \ell^\top \delta_{\text{post}}$ over $\Delta^{\text{RM}}(\bar{M})$ via [`so_optim::solve_lp`].
fn solve_rm_bias_lp(beta_pre: &[f64], l_vec: &[f64], m_bar: f64) -> SoResult<(f64, f64)> {
    let n_pre = beta_pre.len();
    let n_post = l_vec.len();

    // Worst pre-treatment first difference (including step from beta_pre[n_pre - 1] to delta_{-1} = 0).
    let mut max_pre_diff = beta_pre[n_pre - 1].abs();
    for w in beta_pre.windows(2) {
        max_pre_diff = max_pre_diff.max((w[1] - w[0]).abs());
    }
    let bound = m_bar * max_pre_diff;
    if bound <= 1e-15 {
        return Ok((0.0, 0.0));
    }

    // Constraints: -bound <= delta_0 <= bound, and -bound <= delta_t - delta_{t-1} <= bound for t = 1..n_post.
    let mut d_mat = Mat::<f64>::zeros(n_post, n_post);
    d_mat[(0, 0)] = 1.0;
    for t in 1..n_post {
        d_mat[(t, t)] = 1.0;
        d_mat[(t, t - 1)] = -1.0;
    }
    let lower = vec![-bound; n_post];
    let upper = vec![bound; n_post];
    solve_two_sided_box_lp(l_vec, d_mat.as_ref(), &lower, &upper)
}

/// Solve $\min/\max \ell^\top \delta_{\text{post}}$ over $\Delta^{\text{SD}}(M)$ via [`so_optim::solve_lp`].
fn solve_sd_bias_lp(beta_pre: &[f64], l_vec: &[f64], m: f64) -> SoResult<(f64, f64)> {
    let n_pre = beta_pre.len();
    let n_post = l_vec.len();
    let d_m2 = beta_pre[n_pre - 1];

    // Linear operator D on delta_post (n_post x n_post):
    // Row 0: delta_0 - 2*0 + d_{-2} in [-m, m]  => delta_0 in [-m - d_{-2}, m - d_{-2}]
    // Row 1 (if n_post >= 2): delta_1 - 2*delta_0 + 0 in [-m, m]
    // Row t (t >= 2): delta_t - 2*delta_{t-1} + delta_{t-2} in [-m, m]
    let mut d_mat = Mat::<f64>::zeros(n_post, n_post);
    let mut lower = vec![-m; n_post];
    let mut upper = vec![m; n_post];

    d_mat[(0, 0)] = 1.0;
    lower[0] = -m - d_m2;
    upper[0] = m - d_m2;

    if n_post >= 2 {
        d_mat[(1, 1)] = 1.0;
        d_mat[(1, 0)] = -2.0;
    }
    for t in 2..n_post {
        d_mat[(t, t)] = 1.0;
        d_mat[(t, t - 1)] = -2.0;
        d_mat[(t, t - 2)] = 1.0;
    }

    if m <= 1e-15 {
        // Exact linear extrapolation when M = 0: solve D delta = -d_{-2} e_0 directly.
        let mut delta = vec![0.0_f64; n_post];
        for (t, slot) in delta.iter_mut().enumerate() {
            *slot = -((t + 1) as f64) * d_m2;
        }
        let bias: f64 = l_vec.iter().zip(delta.iter()).map(|(&l, &d)| l * d).sum();
        return Ok((bias, bias));
    }

    solve_two_sided_box_lp(l_vec, d_mat.as_ref(), &lower, &upper)
}

/// Solve both $\min \ell^\top \delta$ and $\max \ell^\top \delta$ subject to
/// $l_r \le (D \delta)_r \le u_r$ by translating into standard form for [`so_optim::solve_lp`].
fn solve_two_sided_box_lp(
    l_vec: &[f64],
    d_mat: MatRef<'_, f64>,
    lower: &[f64],
    upper: &[f64],
) -> SoResult<(f64, f64)> {
    let k = l_vec.len();
    let m = d_mat.nrows();
    // Variables: [delta+ (k), delta- (k), s_hi (m), s_lo (m)] >= 0
    // Constraints (2m):
    //   0..m:   D (delta+ - delta-) + s_hi = upper
    //   m..2m: -D (delta+ - delta-) + s_lo = -lower
    let n_vars = 2 * k + 2 * m;
    let n_cons = 2 * m;

    let mut a_lp = Mat::<f64>::zeros(n_cons, n_vars);
    let mut b_lp = vec![0.0_f64; n_cons];
    for r in 0..m {
        for j in 0..k {
            let val = d_mat[(r, j)];
            a_lp[(r, j)] = val;
            a_lp[(r, k + j)] = -val;
            a_lp[(m + r, j)] = -val;
            a_lp[(m + r, k + j)] = val;
        }
        a_lp[(r, 2 * k + r)] = 1.0;
        a_lp[(m + r, 2 * k + m + r)] = 1.0;
        b_lp[r] = upper[r];
        b_lp[m + r] = -lower[r];
    }

    let mut c_min = vec![0.0_f64; n_vars];
    let mut c_max = vec![0.0_f64; n_vars];
    for (j, &lj) in l_vec.iter().enumerate() {
        c_min[j] = lj;
        c_min[k + j] = -lj;
        c_max[j] = -lj;
        c_max[k + j] = lj;
    }

    let ipm_cfg = IpmConfig {
        max_iter: 200,
        tol: 1e-10,
        ..IpmConfig::default()
    };
    let res_min = solve_lp(&c_min, a_lp.as_ref(), &b_lp, &ipm_cfg)?;
    let res_max = solve_lp(&c_max, a_lp.as_ref(), &b_lp, &ipm_cfg)?;

    let bias_lo = res_min.objective;
    let bias_hi = -res_max.objective;
    Ok((bias_lo.min(bias_hi), bias_lo.max(bias_hi)))
}

/// Imbens–Manski (2004) / Stoye (2009) critical value solving
/// $\Phi(c + \Delta / \sigma) - \Phi(-c) = 1 - \alpha$.
fn imbens_manski_crit(id_width: f64, sigma: f64, alpha: f64) -> SoResult<f64> {
    let norm = Normal::standard();
    let z_one = norm.ppf(1.0 - alpha);
    let z_two = norm.ppf(1.0 - 0.5 * alpha);
    if sigma <= 1e-15 || id_width <= 1e-15 {
        return Ok(z_two);
    }
    let ratio = id_width / sigma;
    if ratio > 12.0 {
        return Ok(z_one);
    }
    let target = 1.0 - alpha;
    let f = |c: f64| norm.cdf(c + ratio) - norm.cdf(-c) - target;
    let f_lo = f(z_one);
    let f_hi = f(z_two);
    if f_lo >= 0.0 {
        return Ok(z_one);
    }
    if f_hi <= 0.0 {
        return Ok(z_two);
    }
    brent_root(f, z_one, z_two, 1e-11, 100)
}

fn compute_breakdown_m(
    point_estimate: f64,
    std_error: f64,
    beta_pre: &[f64],
    l_vec: &[f64],
    method: HonestDidMethod,
    alpha: f64,
) -> SoResult<Option<f64>> {
    let make_method = |val: f64| match method {
        HonestDidMethod::RelativeMagnitudes { .. } => {
            HonestDidMethod::RelativeMagnitudes { m_bar: val }
        }
        HonestDidMethod::Smoothness { .. } => HonestDidMethod::Smoothness { m: val },
    };

    let (_, _, ci0) = honest_did_bounds_for_method(
        point_estimate,
        std_error,
        beta_pre,
        l_vec,
        make_method(0.0),
        alpha,
    )?;
    if ci0.contains(0.0) {
        return Ok(Some(0.0));
    }

    let mut lo = 0.0_f64;
    let mut hi = 0.25_f64;
    let mut found = false;
    for _ in 0..30 {
        let (_, _, ci_h) = honest_did_bounds_for_method(
            point_estimate,
            std_error,
            beta_pre,
            l_vec,
            make_method(hi),
            alpha,
        )?;
        if ci_h.contains(0.0) {
            found = true;
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    if !found {
        return Ok(None);
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let (_, _, ci_m) = honest_did_bounds_for_method(
            point_estimate,
            std_error,
            beta_pre,
            l_vec,
            make_method(mid),
            alpha,
        )?;
        if ci_m.contains(0.0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(Some(hi))
}
