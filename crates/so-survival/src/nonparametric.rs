//! Non-parametric survival and cumulative hazard estimators: Kaplan–Meier product-limit
//! curves with Greenwood variance, log-log / linear / log confidence intervals, Brookmeyer–Crowley
//! median survival CIs, Restricted Mean Survival Time (RMST) with exact Greenwood variance,
//! Nelson–Aalen cumulative hazard, and tie-adjusted Fleming–Harrington estimators.

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, MissingPolicy, SoError, SoResult, WeightKind, Weights, validate_positive};
use so_special::NeumaierSum;

use crate::cox::{efron_freq_moments, prepare_typed_weights};
use crate::utils::{validate_alpha, validate_durations, validate_weights_opt, z_critical};

/// Confidence interval transformation for Kaplan–Meier survival curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KmCiMethod {
    /// Complementary log-log transform $\ln(-\ln \hat{S}(t))$ (default, matching `lifelines`
    /// and R `survival::survfit(conf.type = "log-log")`). Guaranteed strictly inside $[0, 1]$.
    #[default]
    LogLog,
    /// Linear (plain) Greenwood interval $\hat{S}(t) \pm z_{1-\alpha/2} \widehat{\mathrm{SE}}(\hat{S}(t))$,
    /// clamped to $[0, 1]$.
    Linear,
    /// Log-transformed exponential interval $\hat{S}(t) \exp(\pm z_{1-\alpha/2} \sqrt{G(t)})$,
    /// matching R `survival::survfit(conf.type = "log")`.
    Log,
}

/// Single row of a survival life table at a distinct observed event or censoring time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LifeTableRow {
    /// Observed time point $t_j$.
    pub time: f64,
    /// Weighted number at risk $n_j$ immediately prior to $t_j$.
    pub n_at_risk: f64,
    /// Weighted number of events $d_j$ occurring at $t_j$.
    pub n_events: f64,
    /// Weighted number of right-censored observations $c_j$ at $t_j$.
    pub n_censored: f64,
    /// Product-limit survival estimate $\hat{S}(t_j)$.
    pub survival: f64,
    /// Greenwood standard error $\widehat{\mathrm{SE}}(\hat{S}(t_j))$.
    pub std_error: f64,
    /// Lower confidence bound at the fitted coverage level.
    pub ci_lower: f64,
    /// Upper confidence bound at the fitted coverage level.
    pub ci_upper: f64,
}

/// Estimated median survival time with Brookmeyer–Crowley confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MedianSurvival {
    /// Median survival point estimate (`None` if $\hat{S}(t)$ never reaches $\le 0.5$).
    pub estimate: Option<f64>,
    /// Brookmeyer–Crowley lower confidence bound (`None` if the lower CI never reaches $\le 0.5$).
    pub ci_lower: Option<f64>,
    /// Brookmeyer–Crowley upper confidence bound (`None` if the upper CI never reaches $\le 0.5$).
    pub ci_upper: Option<f64>,
    /// Nominal coverage level $1 - \alpha$.
    pub level: f64,
}

/// Restricted Mean Survival Time $\widehat{\mathrm{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$
/// with exact Greenwood variance and confidence interval.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RmstResult {
    /// Restriction horizon $\tau > 0$.
    pub tau: f64,
    /// Estimated restricted mean survival time $\int_0^\tau \hat{S}(t)\,dt$.
    pub rmst: f64,
    /// Exact Greenwood variance $\sum_{t_j < \tau} A_j^2 \frac{d_j}{n_j (n_j - d_j)}$.
    pub variance: f64,
    /// Standard error $\sqrt{\text{variance}}$.
    pub std_error: f64,
    /// Two-sided normal confidence interval at the fitted coverage level.
    pub conf_int: ConfInt,
}

/// Aggregated weighted event table at sorted distinct observed times.
pub(crate) struct EventTable {
    pub(crate) timeline: Vec<f64>,
    pub(crate) n_at_risk: Vec<f64>,
    pub(crate) n_events: Vec<f64>,
    pub(crate) n_censored: Vec<f64>,
    /// Squared-weight sum of active events at each time (for IJ variance under `Sampling`).
    pub(crate) w2_events: Vec<f64>,
    /// Squared-weight sum of active censored observations at each time.
    pub(crate) w2_censored: Vec<f64>,
    /// Squared-weight sum of active observations strictly after each time (`T_i > t_j`).
    pub(crate) w2_after: Vec<f64>,
    /// Raw unweighted count of positive-weight event records at each time (for Fleming–Harrington).
    pub(crate) event_record_counts: Vec<usize>,
    pub(crate) total_weight: f64,
    pub(crate) total_events: f64,
    pub(crate) n_obs_raw: usize,
    pub(crate) n_obs: usize,
    pub(crate) n_active: usize,
    pub(crate) n_eff: f64,
    pub(crate) weight_kind: WeightKind,
}

fn assemble_event_table(
    durations: &[f64],
    events: &[bool],
    w: &[f64],
    n_obs_raw: usize,
    n_active: usize,
    n_eff: f64,
    weight_kind: WeightKind,
) -> EventTable {
    let n = durations.len();
    let mut order: Vec<usize> = (0..n).filter(|&i| w[i] > 0.0).collect();
    order.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

    let mut timeline = Vec::new();
    let mut n_events = Vec::new();
    let mut n_censored = Vec::new();
    let mut w2_events = Vec::new();
    let mut w2_censored = Vec::new();
    let mut event_record_counts = Vec::new();

    let mut idx = 0usize;
    let m_ord = order.len();
    while idx < m_ord {
        let t = durations[order[idx]];
        let mut d_sum = NeumaierSum::new();
        let mut c_sum = NeumaierSum::new();
        let mut w2_d_sum = NeumaierSum::new();
        let mut w2_c_sum = NeumaierSum::new();
        let mut d_cnt = 0usize;

        while idx < m_ord && durations[order[idx]] == t {
            let row = order[idx];
            let wi = w[row];
            if events[row] {
                d_sum.add(wi);
                w2_d_sum.add(wi * wi);
                d_cnt += 1;
            } else {
                c_sum.add(wi);
                w2_c_sum.add(wi * wi);
            }
            idx += 1;
        }
        timeline.push(t);
        n_events.push(d_sum.sum());
        n_censored.push(c_sum.sum());
        w2_events.push(w2_d_sum.sum());
        w2_censored.push(w2_c_sum.sum());
        event_record_counts.push(d_cnt);
    }

    let k = timeline.len();
    let mut n_at_risk = vec![0.0_f64; k];
    let mut w2_after = vec![0.0_f64; k];
    let mut risk_acc = NeumaierSum::new();
    let mut total_events = NeumaierSum::new();
    let mut w2_suffix = NeumaierSum::new();
    for j in (0..k).rev() {
        w2_after[j] = w2_suffix.sum();
        risk_acc.add(n_events[j]);
        risk_acc.add(n_censored[j]);
        n_at_risk[j] = risk_acc.sum();
        total_events.add(n_events[j]);
        w2_suffix.add(w2_events[j]);
        w2_suffix.add(w2_censored[j]);
    }

    EventTable {
        timeline,
        n_at_risk,
        n_events,
        n_censored,
        w2_events,
        w2_censored,
        w2_after,
        event_record_counts,
        total_weight: risk_acc.sum(),
        total_events: total_events.sum(),
        n_obs_raw,
        n_obs: n,
        n_active,
        n_eff,
        weight_kind,
    }
}

pub(crate) fn build_event_table(
    durations: &[f64],
    events: &[bool],
    weights: Option<&[f64]>,
) -> SoResult<EventTable> {
    validate_durations("durations", durations, false)?;
    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    let w = validate_weights_opt(n, weights)?;
    let n_active = w.iter().filter(|&&wi| wi > 0.0).count();
    let n_eff = if weights.is_none() {
        n as f64
    } else {
        w.iter().sum()
    };
    let kind = if weights.is_none() {
        WeightKind::Uniform
    } else {
        WeightKind::Analytic
    };
    Ok(assemble_event_table(
        durations, events, &w, n, n_active, n_eff, kind,
    ))
}

fn build_typed_event_table(
    durations: &[f64],
    events: &[bool],
    weights: &Weights,
    missing: MissingPolicy,
    context: &str,
) -> SoResult<EventTable> {
    missing.validate_for_estimation(context)?;
    let n_raw = durations.len();
    if n_raw == 0 {
        return Err(SoError::InsufficientObservations {
            context: context.to_owned(),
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
    if let Some(w_raw) = weights.as_slice()
        && w_raw.len() != n_raw
    {
        return Err(SoError::DimensionMismatch {
            context: "weights".to_owned(),
            expected: n_raw,
            actual: w_raw.len(),
        });
    }

    if missing == MissingPolicy::Raise {
        validate_durations("durations", durations, false)?;
        let prep_w = prepare_typed_weights(weights, n_raw)?;
        return Ok(assemble_event_table(
            durations,
            events,
            &prep_w.values,
            n_raw,
            prep_w.n_active,
            prep_w.n_eff,
            prep_w.kind,
        ));
    }

    // MissingPolicy::Omit: unconditionally reject ±Inf across durations and weights,
    // and listwise omit NaN rows before re-validating sliced weights.
    let mut scan_cols: Vec<(&str, &[f64])> = Vec::with_capacity(2);
    scan_cols.push(("durations", durations));
    if let Some(w_raw) = weights.as_slice() {
        scan_cols.push(("weights", w_raw));
    }
    let kept_rows = missing.listwise_kept_rows(n_raw, &scan_cols)?;
    let w_sub = weights.select_rows(&kept_rows)?;
    if kept_rows.len() == n_raw {
        validate_durations("durations", durations, false)?;
        let prep_w = prepare_typed_weights(&w_sub, n_raw)?;
        return Ok(assemble_event_table(
            durations,
            events,
            &prep_w.values,
            n_raw,
            prep_w.n_active,
            prep_w.n_eff,
            prep_w.kind,
        ));
    }
    let dur_sub: Vec<f64> = kept_rows.iter().map(|&i| durations[i]).collect();
    let ev_sub: Vec<bool> = kept_rows.iter().map(|&i| events[i]).collect();
    validate_durations("durations", &dur_sub, false)?;
    let prep_w = prepare_typed_weights(&w_sub, dur_sub.len())?;
    Ok(assemble_event_table(
        &dur_sub,
        &ev_sub,
        &prep_w.values,
        n_raw,
        prep_w.n_active,
        prep_w.n_eff,
        prep_w.kind,
    ))
}

/// Kaplan–Meier product-limit survival curve estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct KaplanMeier;

/// Fitted Kaplan–Meier survival curve with Greenwood variance, confidence bounds,
/// median survival, RMST, and life table views.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaplanMeierFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ immediately before $t_j$.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at $t_j$.
    pub n_events: Vec<f64>,
    /// Weighted right-censored counts $c_j$ at $t_j$.
    pub n_censored: Vec<f64>,
    /// Product-limit survival probabilities $\hat{S}(t_j)$.
    pub survival: Vec<f64>,
    /// Greenwood variance $\widehat{\mathrm{Var}}(\hat{S}(t_j))$.
    pub variance: Vec<f64>,
    /// Greenwood standard errors $\widehat{\mathrm{SE}}(\hat{S}(t_j))$.
    pub std_error: Vec<f64>,
    /// Lower confidence bounds at level $1 - \alpha$.
    pub ci_lower: Vec<f64>,
    /// Upper confidence bounds at level $1 - \alpha$.
    pub ci_upper: Vec<f64>,
    /// Confidence interval transformation used.
    pub ci_method: KmCiMethod,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of retained observations.
    pub n_obs: usize,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight observation count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
    /// Total weighted observation mass.
    pub total_weight: f64,
    /// Total weighted events observed.
    pub total_events: f64,
    /// Per-time squared active event weights for exact Horvitz–Thompson IJ RMST variance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    w2_events: Vec<f64>,
    /// Per-time squared active censored weights for exact Horvitz–Thompson IJ RMST variance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    w2_censored: Vec<f64>,
    /// Per-time suffix squared active weights ($T_i > t_j$) for exact IJ RMST variance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    w2_after: Vec<f64>,
}

impl KaplanMeier {
    /// Fit a Kaplan–Meier survival curve with default log-log confidence intervals
    /// (matching `lifelines` and R `survival::survfit(conf.type = "log-log")`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<KaplanMeierFit> {
        Self::fit_with_ci(durations, events, weights, alpha, KmCiMethod::LogLog)
    }

    /// Fit a Kaplan–Meier survival curve with an explicit confidence interval transformation.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit_with_ci(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
        ci_method: KmCiMethod,
    ) -> SoResult<KaplanMeierFit> {
        validate_alpha(alpha)?;
        let tbl = build_event_table(durations, events, weights)?;
        Ok(Self::from_event_table(tbl, alpha, ci_method))
    }

    /// Fit a Kaplan–Meier survival curve with typed ADR-005 [`Weights`] and [`MissingPolicy`].
    ///
    /// - `Uniform`: classical Greenwood variance.
    /// - `Frequency`: exact integer row-replication Greenwood variance.
    /// - `Analytic`: positive-scale-invariant normalized Greenwood variance.
    /// - `Sampling`: $O(n \log n)$ Horvitz–Thompson infinitesimal-jackknife (IJ) variance
    ///   (matching R `survival::survfit(weights = pw, robust = TRUE)`), strictly invariant to
    ///   positive weight rescaling.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` inputs, invalid weights,
    /// mismatched dimensions, or invalid `alpha`.
    pub fn fit_weighted(
        durations: &[f64],
        events: &[bool],
        weights: &Weights,
        missing: MissingPolicy,
        alpha: f64,
        ci_method: KmCiMethod,
    ) -> SoResult<KaplanMeierFit> {
        validate_alpha(alpha)?;
        let tbl = build_typed_event_table(
            durations,
            events,
            weights,
            missing,
            "KaplanMeier::fit_weighted",
        )?;
        Ok(Self::from_event_table(tbl, alpha, ci_method))
    }

    fn from_event_table(tbl: EventTable, alpha: f64, ci_method: KmCiMethod) -> KaplanMeierFit {
        let m = tbl.timeline.len();
        let z = z_critical(alpha);
        let is_sampling = tbl.weight_kind == WeightKind::Sampling;

        let mut survival = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);

        let mut s_curr = 1.0_f64;
        let mut log_s_curr = 0.0_f64;
        let mut greenwood_sum = NeumaierSum::new();
        let mut ij_exited_sum = NeumaierSum::new();
        let mut hit_zero = false;

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            if d_j > 0.0 && !hit_zero {
                if d_j >= n_j {
                    s_curr = 0.0;
                    log_s_curr = f64::NEG_INFINITY;
                    hit_zero = true;
                } else {
                    let frac = d_j / n_j;
                    log_s_curr += (-frac).ln_1p();
                    s_curr = log_s_curr.exp().clamp(0.0, 1.0);
                    greenwood_sum.add(d_j / (n_j * (n_j - d_j)));
                }
            }

            let g_j = greenwood_sum.sum();
            let g_eff = if is_sampling && !hit_zero {
                if d_j > 0.0 && n_j > d_j {
                    let v_ev = -1.0 / (n_j - d_j) + g_j;
                    ij_exited_sum.add(tbl.w2_events[j] * v_ev * v_ev);
                }
                if tbl.w2_censored[j] > 0.0 {
                    ij_exited_sum.add(tbl.w2_censored[j] * g_j * g_j);
                }
                (ij_exited_sum.sum() + tbl.w2_after[j] * g_j * g_j).max(0.0)
            } else {
                g_j
            };

            let (var_j, se_j) = if hit_zero || s_curr <= 0.0 {
                (0.0, 0.0)
            } else {
                let v = (s_curr * s_curr * g_eff).max(0.0);
                (v, v.sqrt())
            };

            let (lo, hi) = compute_km_ci(s_curr, log_s_curr, g_eff, se_j, z, ci_method);

            survival.push(s_curr);
            variance.push(var_j);
            std_error.push(se_j);
            ci_lower.push(lo);
            ci_upper.push(hi);
        }

        KaplanMeierFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            survival,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            ci_method,
            alpha,
            n_obs: tbl.n_obs,
            n_obs_raw: tbl.n_obs_raw,
            n_active: tbl.n_active,
            n_eff: tbl.n_eff,
            weight_kind: tbl.weight_kind,
            total_weight: tbl.total_weight,
            total_events: tbl.total_events,
            w2_events: if is_sampling {
                tbl.w2_events
            } else {
                Vec::new()
            },
            w2_censored: if is_sampling {
                tbl.w2_censored
            } else {
                Vec::new()
            },
            w2_after: if is_sampling {
                tbl.w2_after
            } else {
                Vec::new()
            },
        }
    }
}

fn compute_km_ci(
    s: f64,
    log_s: f64,
    g_sum: f64,
    se: f64,
    z: f64,
    method: KmCiMethod,
) -> (f64, f64) {
    if s >= 1.0 {
        return (1.0, 1.0);
    }
    if s <= 0.0 {
        return (0.0, 0.0);
    }
    if g_sum <= 0.0 || !g_sum.is_finite() {
        return (s, s);
    }
    match method {
        KmCiMethod::LogLog => {
            let neg_log_s = -log_s;
            if neg_log_s <= 0.0 || !neg_log_s.is_finite() {
                return (s, s);
            }
            let se_ll = g_sum.sqrt() / neg_log_s;
            let lo = (log_s * (z * se_ll).exp()).exp().clamp(0.0, s);
            let hi = (log_s * (-z * se_ll).exp()).exp().clamp(s, 1.0);
            (lo, hi)
        }
        KmCiMethod::Linear => ((s - z * se).clamp(0.0, 1.0), (s + z * se).clamp(0.0, 1.0)),
        KmCiMethod::Log => {
            let delta = z * g_sum.sqrt();
            let lo = (log_s - delta).exp().clamp(0.0, s);
            let hi = (log_s + delta).exp().clamp(s, 1.0);
            (lo, hi)
        }
    }
}

impl KaplanMeierFit {
    /// Evaluate the right-continuous product-limit survival curve $\hat{S}(t)$ at time `t`.
    ///
    /// Returns `1.0` for `t < timeline[0]` and holds the terminal value for `t >= timeline.last()`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti <= t);
        if pos == 0 {
            1.0
        } else {
            self.survival[pos - 1]
        }
    }

    /// Evaluate the left-continuous limit $\hat{S}(t^-)$ strictly prior to time `t`.
    ///
    /// Returns `1.0` for `t <= timeline[0]`.
    #[must_use]
    pub fn left_survival_at(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        let pos = self.timeline.partition_point(|&ti| ti < t);
        if pos == 0 {
            1.0
        } else {
            self.survival[pos - 1]
        }
    }

    /// Evaluate the empirical failure CDF $\hat{F}(t) = 1 - \hat{S}(t)$ at time `t`.
    #[must_use]
    pub fn cumulative_density_at(&self, t: f64) -> f64 {
        1.0 - self.survival_at(t)
    }

    /// Compute the survival quantile $q \in (0, 1)$ (time at which $1 - \hat{S}(t)$ reaches $q$).
    ///
    /// Matches R `survival::quantile.survfit`: returns the midpoint of any horizontal plateau
    /// where $\hat{S}(t)$ equals $1 - q$ before dropping strictly below $1 - q$, and `None` if
    /// $\hat{S}(t)$ never reaches $\le 1 - q$.
    #[must_use]
    pub fn quantile(&self, q: f64) -> Option<f64> {
        if !q.is_finite() || q <= 0.0 || q >= 1.0 {
            return None;
        }
        let target_s = 1.0 - q;
        let first = self.survival.iter().position(|&s| s <= target_s + 1e-14)?;
        if (self.survival[first] - target_s).abs() <= 1e-14 {
            if let Some(next_drop) = self.survival[(first + 1)..]
                .iter()
                .position(|&s| s < target_s - 1e-14)
            {
                let j = first + 1 + next_drop;
                return Some(0.5 * (self.timeline[first] + self.timeline[j]));
            }
            return Some(self.timeline[first]);
        }
        Some(self.timeline[first])
    }

    /// Compute the median survival time together with its Brookmeyer–Crowley confidence interval.
    #[must_use]
    pub fn median_survival(&self) -> MedianSurvival {
        let estimate = self.quantile(0.5);
        let ci_lower = self
            .ci_lower
            .iter()
            .position(|&v| v <= 0.5 + 1e-14)
            .map(|i| self.timeline[i]);
        let ci_upper = self
            .ci_upper
            .iter()
            .position(|&v| v <= 0.5 + 1e-14)
            .map(|i| self.timeline[i]);

        MedianSurvival {
            estimate,
            ci_lower,
            ci_upper,
            level: 1.0 - self.alpha,
        }
    }

    /// Compute Restricted Mean Survival Time $\widehat{\mathrm{RMST}}(\tau) = \int_0^\tau \hat{S}(t)\,dt$
    /// with exact Greenwood variance $\sum_{t_j < \tau} A_j^2 \frac{d_j}{n_j(n_j - d_j)}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] if `tau <= 0` or non-finite.
    pub fn rmst(&self, tau: f64) -> SoResult<RmstResult> {
        validate_positive("tau", tau)?;

        // Collect all breakpoints in (0, tau] where survival changes or at tau.
        let mut step_times = Vec::new();
        let mut step_indices = Vec::new();
        for (j, &t_j) in self.timeline.iter().enumerate() {
            if t_j < tau {
                step_times.push(t_j);
                step_indices.push(j);
            } else {
                break;
            }
        }

        // Compute total RMST = int_0^tau S(t) dt and remaining area A_j = int_{t_j}^tau S(u) du.
        let k = step_times.len();
        let mut rem_area = vec![0.0_f64; k];
        let mut right_t = tau;
        let mut suffix_area = NeumaierSum::new();
        for idx in (0..k).rev() {
            let j = step_indices[idx];
            let s_after = self.survival[j];
            suffix_area.add(s_after * (right_t - step_times[idx]));
            rem_area[idx] = suffix_area.sum();
            right_t = step_times[idx];
        }
        // Add leading rectangle [0, first_t] with height S(0) = 1.0.
        let rmst = suffix_area.sum() + 1.0 * right_t;

        // Compute RMST variance: exact O(k) Horvitz-Thompson IJ variance under `Sampling`,
        // classical Greenwood variance otherwise.
        let variance = if self.weight_kind == WeightKind::Sampling {
            if k == 0 {
                0.0
            } else {
                let m = self.timeline.len();
                if self.w2_events.len() != m
                    || self.w2_censored.len() != m
                    || self.w2_after.len() != m
                {
                    return Err(SoError::InvalidInput(
                        "KaplanMeierFit::rmst under WeightKind::Sampling requires squared-weight tables (missing from legacy deserialized fit)"
                            .to_owned(),
                    ));
                }
                let mut q_acc = NeumaierSum::new();
                let mut ij_sum = NeumaierSum::new();
                let mut hit_zero = false;
                for idx in 0..k {
                    let j = step_indices[idx];
                    let d_j = self.n_events[j];
                    let n_j = self.n_at_risk[j];
                    let a_j = rem_area[idx];
                    if d_j > 0.0 && d_j >= n_j {
                        let q_prev = q_acc.sum();
                        let w2_rem = self.w2_events[j] + self.w2_censored[j] + self.w2_after[j];
                        ij_sum.add(w2_rem * q_prev * q_prev);
                        hit_zero = true;
                        break;
                    }
                    if d_j > 0.0 && n_j > d_j {
                        q_acc.add(a_j * d_j / (n_j * (n_j - d_j)));
                    }
                    let q_j = q_acc.sum();
                    if d_j > 0.0 && n_j > d_j {
                        let u_ev = q_j - a_j / (n_j - d_j);
                        ij_sum.add(self.w2_events[j] * u_ev * u_ev);
                    }
                    if self.w2_censored[j] > 0.0 {
                        ij_sum.add(self.w2_censored[j] * q_j * q_j);
                    }
                }
                if !hit_zero {
                    let last_j = step_indices[k - 1];
                    let q_last = q_acc.sum();
                    ij_sum.add(self.w2_after[last_j] * q_last * q_last);
                }
                ij_sum.sum().max(0.0)
            }
        } else {
            let mut var_sum = NeumaierSum::new();
            for idx in 0..k {
                let j = step_indices[idx];
                let d_j = self.n_events[j];
                let n_j = self.n_at_risk[j];
                if d_j > 0.0 && n_j > d_j {
                    let a_j = rem_area[idx];
                    var_sum.add(a_j * a_j * d_j / (n_j * (n_j - d_j)));
                }
            }
            var_sum.sum().max(0.0)
        };
        let std_error = variance.sqrt();
        let z = z_critical(self.alpha);
        let conf_int = ConfInt::new(rmst - z * std_error, rmst + z * std_error, 1.0 - self.alpha)?;

        Ok(RmstResult {
            tau,
            rmst,
            variance,
            std_error,
            conf_int,
        })
    }

    /// Return the full structured life table across all observed timeline points.
    #[must_use]
    pub fn life_table(&self) -> Vec<LifeTableRow> {
        let mut rows = Vec::with_capacity(self.timeline.len());
        for j in 0..self.timeline.len() {
            rows.push(LifeTableRow {
                time: self.timeline[j],
                n_at_risk: self.n_at_risk[j],
                n_events: self.n_events[j],
                n_censored: self.n_censored[j],
                survival: self.survival[j],
                std_error: self.std_error[j],
                ci_lower: self.ci_lower[j],
                ci_upper: self.ci_upper[j],
            });
        }
        rows
    }
}

/// Nelson–Aalen non-parametric cumulative hazard estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct NelsonAalen;

/// Fitted Nelson–Aalen cumulative hazard curve with Aalen variance, log-transformed CIs,
/// and Breslow survival $\exp(-\hat{H}(t))$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NelsonAalenFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ at each time.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at each time.
    pub n_events: Vec<f64>,
    /// Weighted censored counts $c_j$ at each time.
    pub n_censored: Vec<f64>,
    /// Cumulative hazard $\hat{H}(t_j) = \sum_{k \le j} d_k / n_k$.
    pub cumulative_hazard: Vec<f64>,
    /// Aalen variance $\hat{V}_H(t_j) = \sum_{k \le j} d_k / n_k^2$.
    pub variance: Vec<f64>,
    /// Standard error $\sqrt{\hat{V}_H(t_j)}$.
    pub std_error: Vec<f64>,
    /// Lower log-transformed confidence bound for $\hat{H}(t_j)$.
    pub ci_lower: Vec<f64>,
    /// Upper log-transformed confidence bound for $\hat{H}(t_j)$.
    pub ci_upper: Vec<f64>,
    /// Breslow survival estimate $\exp(-\hat{H}(t_j))$.
    pub breslow_survival: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of retained observations.
    pub n_obs: usize,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight observation count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
}

impl NelsonAalen {
    /// Fit a Nelson–Aalen cumulative hazard estimator.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<NelsonAalenFit> {
        validate_alpha(alpha)?;
        let tbl = build_event_table(durations, events, weights)?;
        Ok(Self::from_event_table(tbl, alpha))
    }

    /// Fit a Nelson–Aalen cumulative hazard estimator with typed ADR-005 [`Weights`] and
    /// [`MissingPolicy`].
    ///
    /// Uses classical Aalen variance under `Uniform`/`Frequency`/`Analytic` and $O(n \log n)$
    /// Horvitz–Thompson infinitesimal-jackknife variance under `Sampling`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` inputs, invalid weights,
    /// mismatched dimensions, or invalid `alpha`.
    pub fn fit_weighted(
        durations: &[f64],
        events: &[bool],
        weights: &Weights,
        missing: MissingPolicy,
        alpha: f64,
    ) -> SoResult<NelsonAalenFit> {
        validate_alpha(alpha)?;
        let tbl = build_typed_event_table(
            durations,
            events,
            weights,
            missing,
            "NelsonAalen::fit_weighted",
        )?;
        Ok(Self::from_event_table(tbl, alpha))
    }

    fn from_event_table(tbl: EventTable, alpha: f64) -> NelsonAalenFit {
        let m = tbl.timeline.len();
        let z = z_critical(alpha);
        let is_sampling = tbl.weight_kind == WeightKind::Sampling;

        let mut cumulative_hazard = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut breslow_survival = Vec::with_capacity(m);

        let mut h_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();
        let mut ij_exited_sum = NeumaierSum::new();

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            if d_j > 0.0 && n_j > 0.0 {
                h_acc.add(d_j / n_j);
                v_acc.add(d_j / (n_j * n_j));
            }
            let h = h_acc.sum();
            let c_j = v_acc.sum().max(0.0);
            let v = if is_sampling {
                if d_j > 0.0 && n_j > 0.0 {
                    let u_ev = 1.0 / n_j - c_j;
                    ij_exited_sum.add(tbl.w2_events[j] * u_ev * u_ev);
                }
                if tbl.w2_censored[j] > 0.0 {
                    ij_exited_sum.add(tbl.w2_censored[j] * c_j * c_j);
                }
                (ij_exited_sum.sum() + tbl.w2_after[j] * c_j * c_j).max(0.0)
            } else {
                c_j
            };
            let se = v.sqrt();
            let (lo, hi) = log_hazard_ci(h, se, z);

            cumulative_hazard.push(h);
            variance.push(v);
            std_error.push(se);
            ci_lower.push(lo);
            ci_upper.push(hi);
            breslow_survival.push((-h).exp().clamp(0.0, 1.0));
        }

        NelsonAalenFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            cumulative_hazard,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            breslow_survival,
            alpha,
            n_obs: tbl.n_obs,
            n_obs_raw: tbl.n_obs_raw,
            n_active: tbl.n_active,
            n_eff: tbl.n_eff,
            weight_kind: tbl.weight_kind,
        }
    }
}

impl NelsonAalenFit {
    /// Evaluate the right-continuous cumulative hazard $\hat{H}(t)$ at time `t`.
    #[must_use]
    pub fn cumulative_hazard_at(&self, t: f64) -> f64 {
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

    /// Evaluate the Breslow survival function $\exp(-\hat{H}(t))$ at time `t`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        (-self.cumulative_hazard_at(t)).exp().clamp(0.0, 1.0)
    }
}

/// Tie-adjusted Fleming–Harrington cumulative hazard and survival estimator
/// (matching R `survival::survfit(type = "fh")`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FlemingHarrington;

/// Fitted Fleming–Harrington cumulative hazard and survival curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlemingHarringtonFit {
    /// Sorted unique observed times $t_1 < t_2 < \dots < t_m$.
    pub timeline: Vec<f64>,
    /// Weighted number at risk $n_j$ at each time.
    pub n_at_risk: Vec<f64>,
    /// Weighted event counts $d_j$ at each time.
    pub n_events: Vec<f64>,
    /// Weighted censored counts $c_j$ at each time.
    pub n_censored: Vec<f64>,
    /// Tie-adjusted Fleming–Harrington cumulative hazard $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub cumulative_hazard: Vec<f64>,
    /// Tie-adjusted cumulative hazard variance.
    pub variance: Vec<f64>,
    /// Cumulative hazard standard errors.
    pub std_error: Vec<f64>,
    /// Lower log-transformed confidence bound for $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub ci_lower: Vec<f64>,
    /// Upper log-transformed confidence bound for $\hat{H}_{\mathrm{FH}}(t_j)$.
    pub ci_upper: Vec<f64>,
    /// Fleming–Harrington survival estimate $\exp(-\hat{H}_{\mathrm{FH}}(t_j))$.
    pub survival: Vec<f64>,
    /// Significance level $\alpha \in (0, 1)$.
    pub alpha: f64,
    /// Number of retained observations.
    pub n_obs: usize,
    /// Raw input observation count prior to [`MissingPolicy::Omit`].
    #[serde(default)]
    pub n_obs_raw: usize,
    /// Active positive-weight observation count ($|\{i : w_i > 0\}|$).
    #[serde(default)]
    pub n_active: usize,
    /// Effective sample size ($N_f$ for `Frequency`, `n_active` otherwise).
    #[serde(default)]
    pub n_eff: f64,
    /// Observation weight semantics used in estimation.
    #[serde(default)]
    pub weight_kind: WeightKind,
}

impl FlemingHarrington {
    /// Fit the tie-adjusted Fleming–Harrington cumulative hazard estimator matching
    /// R `survival::survfit(type = "fh")`.
    ///
    /// At each tied event time $t_j$ with $m_j$ event records and total event weight $d_j$,
    /// computes $\Delta \hat{H}_{\mathrm{FH}}(t_j) = \sum_{l=0}^{m_j - 1} \frac{d_j / m_j}{n_j - (l / m_j) d_j}$,
    /// which reduces exactly to $\sum_{l=0}^{d_j - 1} \frac{1}{n_j - l}$ for unweighted data.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `durations`, `events`, `weights`, or `alpha` are invalid.
    pub fn fit(
        durations: &[f64],
        events: &[bool],
        weights: Option<&[f64]>,
        alpha: f64,
    ) -> SoResult<FlemingHarringtonFit> {
        validate_alpha(alpha)?;
        let tbl = build_event_table(durations, events, weights)?;
        Self::from_event_table(tbl, alpha)
    }

    /// Fit the tie-adjusted Fleming–Harrington cumulative hazard estimator with typed ADR-005
    /// [`Weights`] and [`MissingPolicy`].
    ///
    /// - `Frequency`: exact row-replication tie steps over $M_j = \sum_{i \in \mathcal{E}_j} w_i$
    ///   unit events (using $O(1)$ Euler–Maclaurin / polygamma moments for $M_j > 1024$).
    /// - `Analytic`: positive-scale-invariant Therneau tie-adjusted increments.
    /// - `Sampling`: positive-scale-invariant Therneau tie-adjusted increments with exact
    ///   $O(n \log n)$ Horvitz–Thompson infinitesimal-jackknife variance (matching R
    ///   `survival::survfit(weights = pw, robust = TRUE, stype = 2, ctype = 2)`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on `MissingPolicy::Propagate`, `±Inf` inputs, invalid weights,
    /// mismatched dimensions, or invalid `alpha`.
    pub fn fit_weighted(
        durations: &[f64],
        events: &[bool],
        weights: &Weights,
        missing: MissingPolicy,
        alpha: f64,
    ) -> SoResult<FlemingHarringtonFit> {
        validate_alpha(alpha)?;
        let tbl = build_typed_event_table(
            durations,
            events,
            weights,
            missing,
            "FlemingHarrington::fit_weighted",
        )?;
        Self::from_event_table(tbl, alpha)
    }

    fn from_event_table(tbl: EventTable, alpha: f64) -> SoResult<FlemingHarringtonFit> {
        let m = tbl.timeline.len();
        let z = z_critical(alpha);
        let is_frequency = tbl.weight_kind == WeightKind::Frequency;
        let is_sampling = tbl.weight_kind == WeightKind::Sampling;

        let mut cumulative_hazard = Vec::with_capacity(m);
        let mut variance = Vec::with_capacity(m);
        let mut std_error = Vec::with_capacity(m);
        let mut ci_lower = Vec::with_capacity(m);
        let mut ci_upper = Vec::with_capacity(m);
        let mut survival = Vec::with_capacity(m);

        let mut h_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();
        let mut c_ij_acc = NeumaierSum::new();
        let mut ij_exited_sum = NeumaierSum::new();

        for j in 0..m {
            let n_j = tbl.n_at_risk[j];
            let d_j = tbl.n_events[j];
            let m_j = tbl.event_record_counts[j];
            let mut ev_unit_jump = 0.0_f64;
            let mut tie_self_corr = 0.0_f64;
            if d_j > 0.0 && m_j > 0 && n_j > 0.0 {
                let rest = (n_j - d_j).max(0.0);
                if is_frequency {
                    let m_freq = d_j.round() as u64;
                    if m_freq <= 1024 {
                        for l in 0..m_freq {
                            let denom = rest + ((m_freq - l) as f64);
                            if denom > 0.0 {
                                let inc = 1.0 / denom;
                                h_acc.add(inc);
                                v_acc.add(inc * inc);
                            }
                        }
                    } else {
                        let mom = efron_freq_moments(rest, m_freq as f64, m_freq)?;
                        h_acc.add(mom.j1);
                        v_acc.add(mom.j2.max(0.0));
                    }
                } else {
                    let w_bar = d_j / (m_j as f64);
                    let mut sum_inv_denom = 0.0_f64;
                    for l in 0..m_j {
                        // Cancellation-free denominator: (n_j - d_j) + (1 - l / m_j) * d_j
                        let frac_l = (l as f64) / (m_j as f64);
                        let frac_rem = ((m_j - l) as f64) / (m_j as f64);
                        let denom = rest + frac_rem * d_j;
                        if denom > 0.0 {
                            let inc = w_bar / denom;
                            h_acc.add(inc);
                            v_acc.add(inc * inc);
                            sum_inv_denom += 1.0 / denom;
                            if is_sampling {
                                let inv_d2 = w_bar / (denom * denom);
                                c_ij_acc.add(inv_d2);
                                tie_self_corr += frac_l * inv_d2;
                            }
                        }
                    }
                    ev_unit_jump = sum_inv_denom / (m_j as f64);
                }
            }
            let h = h_acc.sum();
            let v = if is_sampling {
                let c_j = c_ij_acc.sum().max(0.0);
                if d_j > 0.0 && n_j > 0.0 {
                    let u_ev = ev_unit_jump + tie_self_corr - c_j;
                    ij_exited_sum.add(tbl.w2_events[j] * u_ev * u_ev);
                }
                if tbl.w2_censored[j] > 0.0 {
                    ij_exited_sum.add(tbl.w2_censored[j] * c_j * c_j);
                }
                (ij_exited_sum.sum() + tbl.w2_after[j] * c_j * c_j).max(0.0)
            } else {
                v_acc.sum().max(0.0)
            };
            let se = v.sqrt();
            let (lo, hi) = log_hazard_ci(h, se, z);

            cumulative_hazard.push(h);
            variance.push(v);
            std_error.push(se);
            ci_lower.push(lo);
            ci_upper.push(hi);
            survival.push((-h).exp().clamp(0.0, 1.0));
        }

        Ok(FlemingHarringtonFit {
            timeline: tbl.timeline,
            n_at_risk: tbl.n_at_risk,
            n_events: tbl.n_events,
            n_censored: tbl.n_censored,
            cumulative_hazard,
            variance,
            std_error,
            ci_lower,
            ci_upper,
            survival,
            alpha,
            n_obs: tbl.n_obs,
            n_obs_raw: tbl.n_obs_raw,
            n_active: tbl.n_active,
            n_eff: tbl.n_eff,
            weight_kind: tbl.weight_kind,
        })
    }
}

impl FlemingHarringtonFit {
    /// Evaluate the right-continuous Fleming–Harrington cumulative hazard at time `t`.
    #[must_use]
    pub fn cumulative_hazard_at(&self, t: f64) -> f64 {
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

    /// Evaluate the Fleming–Harrington survival function $\exp(-\hat{H}_{\mathrm{FH}}(t))$ at time `t`.
    #[must_use]
    pub fn survival_at(&self, t: f64) -> f64 {
        (-self.cumulative_hazard_at(t)).exp().clamp(0.0, 1.0)
    }
}

#[inline]
fn log_hazard_ci(h: f64, se: f64, z: f64) -> (f64, f64) {
    if h <= 0.0 || se <= 0.0 || !se.is_finite() {
        (h.max(0.0), h.max(0.0))
    } else {
        let log_factor = z * se / h;
        let lo = h * (-log_factor).exp();
        let hi = h * log_factor.exp();
        (lo, hi)
    }
}

#[cfg(test)]
mod rmst_sampling_tests {
    use super::*;

    #[test]
    fn km_rmst_sampling_refuses_legacy_deserialized_fit_without_w2_moments() {
        let time = [1.0, 2.0, 2.0, 4.0, 5.0, 7.0];
        let event = [true, true, true, false, true, true];
        let pw = vec![1.5, 0.7, 2.2, 1.1, 0.9, 1.8];
        let mut km = KaplanMeier::fit_weighted(
            &time,
            &event,
            &Weights::sampling(pw).expect("valid sampling weights"),
            MissingPolicy::Raise,
            0.05,
            KmCiMethod::LogLog,
        )
        .expect("sampling KM fit");
        // Simulate legacy serialized JSON lacking private w2_* arrays.
        km.w2_events.clear();
        km.w2_censored.clear();
        km.w2_after.clear();
        assert!(matches!(km.rmst(6.0), Err(SoError::InvalidInput(_))));
    }
}
