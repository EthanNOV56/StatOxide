//! $K$-sample and stratified weighted survival comparison tests: Log-Rank, Gehan–Breslow–Wilcoxon,
//! Tarone–Ware, Peto–Peto, and the general Fleming–Harrington $G^{\rho,\gamma}$ family with
//! exact hypergeometric covariance matrices matching R `survival::survdiff` and
//! `lifelines.statistics.{logrank_test, multivariate_logrank_test}`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{Alternative, HypothesisTest, SoError, SoResult, validate_finite_slice};
use so_linalg::{Mat, dot};

use crate::utils::{chisq_sf, invert_info_matrix, quad_form, serde_mat, validate_durations};

/// Weighting scheme for $K$-sample weighted log-rank / Fleming–Harrington survival tests.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum LogRankWeight {
    /// Mantel–Haenszel / Log-Rank test ($w_j = 1$, equivalent to $\rho = 0, \gamma = 0$).
    #[default]
    LogRank,
    /// Gehan–Breslow–Wilcoxon test ($w_j = n_j$, emphasizing early differences).
    WilcoxonBreslow,
    /// Tarone–Ware test ($w_j = \sqrt{n_j}$, intermediate early/late emphasis).
    TaroneWare,
    /// Peto–Peto modified survival test ($w_j = \tilde{S}(t_j) = \prod_{k \le j} \frac{n_k + 1 - d_k}{n_k + 1}$).
    PetoPeto,
    /// General Fleming–Harrington $G^{\rho, \gamma}$ weight
    /// $w_j = \hat{S}(t_j^-)^\rho (1 - \hat{S}(t_j^-))^\gamma$ with $\rho \ge 0, \gamma \ge 0$.
    FlemingHarrington {
        /// Exponent $\rho \ge 0$ on left-continuous pooled survival $\hat{S}(t_j^-)$.
        rho: f64,
        /// Exponent $\gamma \ge 0$ on $1 - \hat{S}(t_j^-)$.
        gamma: f64,
    },
}

impl LogRankWeight {
    fn validate(self) -> SoResult<()> {
        if let Self::FlemingHarrington { rho, gamma } = self {
            if !rho.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "FlemingHarrington::rho".to_owned(),
                    index: 0,
                });
            }
            if !gamma.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "FlemingHarrington::gamma".to_owned(),
                    index: 0,
                });
            }
            if rho < 0.0 || gamma < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Fleming-Harrington (rho, gamma) must be non-negative, got ({rho}, {gamma})"
                )));
            }
        }
        Ok(())
    }

    fn display_name(self) -> String {
        match self {
            Self::LogRank => "Log-Rank test".to_owned(),
            Self::WilcoxonBreslow => "Gehan-Breslow-Wilcoxon test".to_owned(),
            Self::TaroneWare => "Tarone-Ware test".to_owned(),
            Self::PetoPeto => "Peto-Peto test".to_owned(),
            Self::FlemingHarrington { rho, gamma } => {
                format!("Fleming-Harrington G({rho:.2}, {gamma:.2}) test")
            }
        }
    }
}

/// Complete result of a $K$-sample (optionally stratified) weighted survival comparison test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogRankTestResult {
    /// Standardized omnibus $\chi^2_{K-1}$ hypothesis test result.
    pub test: HypothesisTest,
    /// Sorted unique group identifiers observed in the sample.
    pub group_ids: Vec<usize>,
    /// Unweighted observed event counts $O_g$ per group.
    pub observed: Vec<f64>,
    /// Unweighted expected event counts $E_g$ per group under the null.
    pub expected: Vec<f64>,
    /// Weighted score vector $U_g = \sum_s \sum_j w_{sj} (d_{sjg} - e_{sjg})$.
    pub weighted_score: Vec<f64>,
    /// Full $K \times K$ exact hypergeometric covariance matrix summed over strata.
    #[serde(with = "serde_mat")]
    pub covariance: Mat<f64>,
    /// Weight scheme applied.
    pub weight_scheme: LogRankWeight,
    /// Number of strata combined.
    pub n_strata: usize,
}

/// Perform a $K$-sample (optionally stratified) weighted log-rank / Fleming–Harrington test
/// comparing survival distributions across $K \ge 2$ groups.
///
/// Matches R `survival::survdiff` (for `LogRank` and `FlemingHarrington { rho, gamma: 0.0 }`)
/// and `lifelines.statistics.{logrank_test, multivariate_logrank_test}` (for `LogRank`,
/// `WilcoxonBreslow`, `TaroneWare`, `PetoPeto`, and `FlemingHarrington`).
///
/// # Errors
///
/// Returns [`SoError`] on invalid durations, dimension mismatches, negative Fleming–Harrington
/// parameters, fewer than 2 distinct groups, or a degenerate zero-variance covariance matrix.
pub fn weighted_logrank_test(
    durations: &[f64],
    events: &[bool],
    groups: &[usize],
    strata_opt: Option<&[usize]>,
    weight_scheme: LogRankWeight,
) -> SoResult<LogRankTestResult> {
    validate_durations("durations", durations, false)?;
    weight_scheme.validate()?;

    let n = durations.len();
    if events.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "events".to_owned(),
            expected: n,
            actual: events.len(),
        });
    }
    if groups.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "groups".to_owned(),
            expected: n,
            actual: groups.len(),
        });
    }
    if let Some(strata) = strata_opt
        && strata.len() != n
    {
        return Err(SoError::DimensionMismatch {
            context: "strata".to_owned(),
            expected: n,
            actual: strata.len(),
        });
    }

    // Map arbitrary group labels to deterministic sorted indices 0..K.
    let mut group_map: BTreeMap<usize, usize> = BTreeMap::new();
    for &g in groups {
        group_map.entry(g).or_insert(0);
    }
    let k = group_map.len();
    if k < 2 {
        return Err(SoError::InvalidInput(format!(
            "weighted_logrank_test requires at least 2 distinct groups, got {k}"
        )));
    }
    let mut group_ids = Vec::with_capacity(k);
    for (idx, (&gid, slot)) in group_map.iter_mut().enumerate() {
        *slot = idx;
        group_ids.push(gid);
    }
    let mapped_groups: Vec<usize> = groups.iter().map(|g| group_map[g]).collect();

    // Partition observation indices by stratum.
    let mut strata_buckets: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    match strata_opt {
        Some(strata) => {
            for (i, &s) in strata.iter().enumerate() {
                strata_buckets.entry(s).or_default().push(i);
            }
        }
        None => {
            strata_buckets.insert(0, (0..n).collect());
        }
    }

    let n_strata = strata_buckets.len();
    let mut observed = vec![0.0_f64; k];
    let mut expected = vec![0.0_f64; k];
    let mut score = vec![0.0_f64; k];
    let mut cov = Mat::<f64>::zeros(k, k);

    for mut indices in strata_buckets.into_values() {
        accumulate_stratum(
            durations,
            events,
            &mapped_groups,
            &mut indices,
            k,
            weight_scheme,
            &mut StratumAccum {
                observed: &mut observed,
                expected: &mut expected,
                score: &mut score,
                cov: &mut cov,
            },
        );
    }

    // Drop the last redundant group (rows/cols 0..k-1) and evaluate U_sub^T V_sub^+ U_sub.
    let sub_dim = k - 1;
    let v_sub = Mat::from_fn(sub_dim, sub_dim, |i, j| cov[(i, j)]);
    let u_sub = &score[..sub_dim];

    let (stat, eff_df) = match invert_info_matrix(v_sub.as_ref()) {
        Ok((v_inv, rank)) if rank > 0 => (quad_form(u_sub, v_inv.as_ref())?.max(0.0), rank as f64),
        _ => (0.0, sub_dim as f64),
    };
    let p_value = chisq_sf(stat, eff_df)?;

    let test = HypothesisTest {
        test_name: if n_strata > 1 {
            format!(
                "Stratified {} ({n_strata} strata)",
                weight_scheme.display_name()
            )
        } else {
            weight_scheme.display_name()
        },
        statistic: stat,
        p_value,
        df: Some(eff_df),
        alternative: Alternative::TwoSided,
        estimate: None,
        null_value: Some(0.0),
        conf_int: None,
    };

    Ok(LogRankTestResult {
        test,
        group_ids,
        observed,
        expected,
        weighted_score: score,
        covariance: cov,
        weight_scheme,
        n_strata,
    })
}

/// Convenience two-sample unweighted log-rank test comparing survival curves of groups A and B.
///
/// # Errors
///
/// Propagates validation errors from [`weighted_logrank_test`].
pub fn logrank_test(
    durations_a: &[f64],
    events_a: &[bool],
    durations_b: &[f64],
    events_b: &[bool],
) -> SoResult<LogRankTestResult> {
    if durations_a.is_empty() || durations_b.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "logrank_test".to_owned(),
            required: 1,
            actual: durations_a.len().min(durations_b.len()),
        });
    }
    if durations_a.len() != events_a.len() {
        return Err(SoError::DimensionMismatch {
            context: "events_a".to_owned(),
            expected: durations_a.len(),
            actual: events_a.len(),
        });
    }
    if durations_b.len() != events_b.len() {
        return Err(SoError::DimensionMismatch {
            context: "events_b".to_owned(),
            expected: durations_b.len(),
            actual: events_b.len(),
        });
    }

    let n_a = durations_a.len();
    let n_b = durations_b.len();
    let mut durations = Vec::with_capacity(n_a + n_b);
    durations.extend_from_slice(durations_a);
    durations.extend_from_slice(durations_b);

    let mut events = Vec::with_capacity(n_a + n_b);
    events.extend_from_slice(events_a);
    events.extend_from_slice(events_b);

    let mut groups = Vec::with_capacity(n_a + n_b);
    groups.resize(n_a, 0);
    groups.resize(n_a + n_b, 1);

    weighted_logrank_test(&durations, &events, &groups, None, LogRankWeight::LogRank)
}

/// Perform Tarone's (1975) 1-df ordered log-rank trend test across $K \ge 2$ ordered groups
/// using the exact hypergeometric score vector and covariance matrix from [`weighted_logrank_test`].
///
/// Computes $\chi^2_{\text{trend}} = (c^\top U)^2 / (c^\top V c) \sim \chi^2_1$, where $U$ and $V$
/// are the (optionally stratified and weighted) score vector and covariance matrix ordered by
/// ascending unique group identifiers (`group_ids`).
///
/// When `scores` is `None`, assigns equally spaced linear scores `1.0, 2.0, ..., K as f64`.
/// When `scores` is `Some(c)`, `c.len()` must equal the number of distinct groups $K$ and
/// must not be constant. The signed standardized trend $z$-statistic $c^\top U / \sqrt{c^\top V c}$
/// is stored in [`HypothesisTest::estimate`].
///
/// # Errors
///
/// Returns [`SoError`] on invalid inputs from [`weighted_logrank_test`], score length mismatch,
/// non-finite or constant scores, or degenerate zero trend variance $c^\top V c \le 0$.
pub fn logrank_trend_test(
    durations: &[f64],
    events: &[bool],
    groups: &[usize],
    scores: Option<&[f64]>,
    strata_opt: Option<&[usize]>,
    weight_scheme: LogRankWeight,
) -> SoResult<HypothesisTest> {
    let base = weighted_logrank_test(durations, events, groups, strata_opt, weight_scheme)?;
    let k = base.group_ids.len();

    let c: Vec<f64> = match scores {
        Some(s) => {
            if s.len() != k {
                return Err(SoError::DimensionMismatch {
                    context: "logrank_trend_test scores (one score per distinct sorted group)"
                        .to_owned(),
                    expected: k,
                    actual: s.len(),
                });
            }
            validate_finite_slice("scores", s)?;
            let min_s = s.iter().copied().fold(f64::INFINITY, f64::min);
            let max_s = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if (max_s - min_s).abs() <= 1e-15 {
                return Err(SoError::InvalidInput(
                    "logrank_trend_test requires non-constant group trend scores".to_owned(),
                ));
            }
            s.to_vec()
        }
        None => (1..=k).map(|idx| idx as f64).collect(),
    };

    let num = dot(&c, &base.weighted_score)?;
    let var = quad_form(&c, base.covariance.as_ref())?;
    if !var.is_finite() || var <= 1e-300 {
        return Err(SoError::NumericalInstability(
            "logrank_trend_test: trend score variance is zero or non-finite".to_owned(),
        ));
    }

    let stat = ((num * num) / var).max(0.0);
    let z_stat = num / var.sqrt();
    let p_value = chisq_sf(stat, 1.0)?;

    let test_name = if base.n_strata > 1 {
        format!(
            "Stratified Tarone {} Trend test ({} strata)",
            weight_scheme.display_name(),
            base.n_strata
        )
    } else {
        format!("Tarone {} Trend test", weight_scheme.display_name())
    };

    Ok(HypothesisTest {
        test_name,
        statistic: stat,
        p_value,
        df: Some(1.0),
        alternative: Alternative::TwoSided,
        estimate: Some(z_stat),
        null_value: Some(0.0),
        conf_int: None,
    })
}

struct StratumAccum<'a> {
    observed: &'a mut [f64],
    expected: &'a mut [f64],
    score: &'a mut [f64],
    cov: &'a mut Mat<f64>,
}

fn accumulate_stratum(
    durations: &[f64],
    events: &[bool],
    groups: &[usize],
    indices: &mut [usize],
    k: usize,
    weight_scheme: LogRankWeight,
    acc: &mut StratumAccum<'_>,
) {
    indices.sort_by(|&a, &b| durations[a].total_cmp(&durations[b]));

    let mut at_risk = vec![0usize; k];
    for &i in indices.iter() {
        at_risk[groups[i]] += 1;
    }
    let mut total_at_risk = indices.len();

    let mut d_g = vec![0usize; k];
    let mut c_g = vec![0usize; k];

    // Track pooled left-continuous KM survival S(t^-) and Peto survival S_tilde(t).
    let mut km_prev = 1.0_f64;
    let mut peto_curr = 1.0_f64;

    let mut pos = 0usize;
    let m = indices.len();
    while pos < m {
        let t = durations[indices[pos]];
        d_g.fill(0);
        c_g.fill(0);
        let mut d_tot = 0usize;
        let mut c_tot = 0usize;

        while pos < m && durations[indices[pos]] == t {
            let i = indices[pos];
            let g = groups[i];
            if events[i] {
                d_g[g] += 1;
                d_tot += 1;
            } else {
                c_g[g] += 1;
                c_tot += 1;
            }
            pos += 1;
        }

        if d_tot > 0 && total_at_risk > 0 {
            let n_j = total_at_risk as f64;
            let d_j = d_tot as f64;

            // Update Peto-Peto modified survival at t_j before evaluating weight.
            peto_curr *= (n_j + 1.0 - d_j) / (n_j + 1.0);

            let w_j = match weight_scheme {
                LogRankWeight::LogRank => 1.0,
                LogRankWeight::WilcoxonBreslow => n_j,
                LogRankWeight::TaroneWare => n_j.sqrt(),
                LogRankWeight::PetoPeto => peto_curr,
                LogRankWeight::FlemingHarrington { rho, gamma } => {
                    let s_term = if rho == 0.0 {
                        1.0
                    } else {
                        km_prev.clamp(0.0, 1.0).powf(rho)
                    };
                    let f_term = if gamma == 0.0 {
                        1.0
                    } else {
                        (1.0 - km_prev).clamp(0.0, 1.0).powf(gamma)
                    };
                    s_term * f_term
                }
            };

            let w_sq = w_j * w_j;
            let var_factor = if total_at_risk > 1 {
                w_sq * d_j * (n_j - d_j) / (n_j - 1.0)
            } else {
                0.0
            };

            for g in 0..k {
                let n_jg = at_risk[g] as f64;
                let d_jg = d_g[g] as f64;
                let e_jg = d_j * (n_jg / n_j);
                acc.observed[g] += d_jg;
                acc.expected[g] += e_jg;
                acc.score[g] += w_j * (d_jg - e_jg);

                if var_factor > 0.0 && at_risk[g] > 0 {
                    let p_g = n_jg / n_j;
                    acc.cov[(g, g)] += var_factor * p_g * (1.0 - p_g);
                    for h in (g + 1)..k {
                        if at_risk[h] > 0 {
                            let p_h = (at_risk[h] as f64) / n_j;
                            let off = -var_factor * p_g * p_h;
                            acc.cov[(g, h)] += off;
                            acc.cov[(h, g)] += off;
                        }
                    }
                }
            }

            // Advance pooled KM survival S(t_j) for the next event time's S(t^-).
            km_prev *= (n_j - d_j) / n_j;
        }

        for g in 0..k {
            at_risk[g] -= d_g[g] + c_g[g];
        }
        total_at_risk -= d_tot + c_tot;
    }
}
