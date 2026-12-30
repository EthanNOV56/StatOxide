//! Internal raw HC0, one-way CR0, composable 1D HAC, and panel Driscoll–Kraay
//! variance/SE reductions over signed contributions.

use std::f64::consts::PI;

use so_core::{HacKernel, SoError, SoResult};
use so_linalg::{
    accurate_mean, group_sum_slice_coded_into, l2_norm, neumaier_sum, pow2_exponent,
    scale_by_pow2_exp, two_prod,
};
use so_special::NeumaierSum;

use crate::estimate::{Cr0RestrictionKind, EstimateInner, LeafRecord};
use crate::infer::{HacBandwidth, HacSpec, InferenceVcov, TwoWayPsdPolicy};
use crate::sample::SampleInner;
use crate::support::Support;

/// Reusable $O(G)$ / $O(T)$ scratch buffers for CR0, TwoWayCluster, HAC, and Driscoll–Kraay reductions.
#[derive(Debug, Default)]
pub(crate) struct ClusterScratch {
    sums: Vec<f64>,
    sums2: Vec<f64>,
    sums12: Vec<f64>,
    comp: Vec<so_linalg::NeumaierSum>,
    norm_buf: Vec<f64>,
    cgm_terms: Vec<f64>,
}

/// Resolved two-way CGM variance metadata produced during 1D reduction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TwoWayReductionMeta {
    pub(crate) raw_var: f64,
    pub(crate) was_clipped: bool,
}

/// Resolved HAC / Driscoll–Kraay metadata produced during reduction for audit explanations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HacReductionMeta {
    pub(crate) time_periods: usize,
    pub(crate) resolved_bandwidth: f64,
    pub(crate) resolved_max_lag: usize,
}

pub(crate) use so_linalg::exact_pow2_scale;

/// Evaluate HAC lag kernel weight $k(z)$ at normalized lag ratio $z = \ell / b$.
///
/// Uses a 4-term Horner Taylor expansion for `QuadraticSpectral` when $x = 1.2\pi|z| \le 0.05$
/// (remainder $< 3\times 10^{-17} < 0.15\text{ ULP}$, avoiding catastrophic cancellation in
/// $\sin(x)/x - \cos(x)$), avoids `x * x` overflow for $x \ge 10^{153}$, returns `0.0` for
/// $|z| \ge 10^{162}$ or $\pm\infty$ (where $|k_{\text{QS}}(z)| < 2^{-1075}$), and preserves `NaN`.
///
/// Shared by `so-infer` composable HAC / Driscoll–Kraay reductions and `so-reg` matrix HAC.
#[inline]
#[must_use]
pub fn hac_kernel_weight(kernel: HacKernel, z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let az = z.abs();
    match kernel {
        HacKernel::Bartlett => {
            if az < 1.0 {
                1.0 - az
            } else {
                0.0
            }
        }
        HacKernel::Parzen => {
            if az <= 0.5 {
                1.0 - 6.0 * az * az + 6.0 * az * az * az
            } else if az <= 1.0 {
                let om = 1.0 - az;
                2.0 * om * om * om
            } else {
                0.0
            }
        }
        HacKernel::QuadraticSpectral => {
            if !az.is_finite() || az >= 1.0e162 {
                return 0.0;
            }
            let x = 1.2 * PI * az;
            if x <= 0.05 {
                let x2 = x * x;
                1.0 - x2 * (0.1 - x2 * ((1.0 / 280.0) - x2 * (1.0 / 15_120.0)))
            } else if x >= 1.0e153 {
                (3.0 * (x.sin() / x - x.cos()) / x) / x
            } else {
                3.0 * (x.sin() / x - x.cos()) / (x * x)
            }
        }
    }
}

/// Scale-invariant 1D Andrews (1991) AR(1) automatic bandwidth matching R `sandwich::bwAndrews`.
fn auto_bandwidth_andrews_1d(c_norm: &[f64], kernel: HacKernel) -> SoResult<f64> {
    let t_len = c_norm.len();
    if t_len < 3 {
        return Err(SoError::InsufficientObservations {
            context: "AutoAndrews1991 requires at least 3 time periods".to_owned(),
            required: 3,
            actual: t_len,
        });
    }
    let prev_slice = &c_norm[..t_len - 1];
    let curr_slice = &c_norm[1..];
    let mean_prev = accurate_mean(prev_slice)?;
    let mean_curr = accurate_mean(curr_slice)?;

    let mut s_xx_acc = NeumaierSum::new();
    let mut s_xy_acc = NeumaierSum::new();
    for (&p, &c) in prev_slice.iter().zip(curr_slice.iter()) {
        let dp = p - mean_prev;
        let dc = c - mean_curr;
        s_xx_acc.add(dp * dp);
        s_xy_acc.add(dc * dp);
    }
    let s_xx = s_xx_acc.sum();
    if s_xx == 0.0 {
        return Ok(0.0);
    }
    let rho = s_xy_acc.sum() / s_xx;
    if !rho.is_finite() || rho.abs() >= 1.0 - 1e-6 {
        return Err(SoError::NumericalInstability(format!(
            "Andrews AR(1) automatic HAC bandwidth encountered unit-root/explosive autocorrelation |rho|={:.6} >= 1; stationarity violated or specify FixedLags",
            rho.abs()
        )));
    }
    if rho == 0.0 {
        return Ok(0.0);
    }
    let tf = t_len as f64;
    let rho2 = rho * rho;
    let bw = match kernel {
        HacKernel::Bartlett => {
            let om_r2 = 1.0 - rho2;
            let alpha1 = (4.0 * rho2) / (om_r2 * om_r2);
            1.1447 * (alpha1 * tf).cbrt()
        }
        HacKernel::Parzen => {
            let om_r = 1.0 - rho;
            let alpha2 = (4.0 * rho2) / om_r.powi(4);
            2.6614 * (alpha2 * tf).powf(0.2)
        }
        HacKernel::QuadraticSpectral => {
            let om_r = 1.0 - rho;
            let alpha2 = (4.0 * rho2) / om_r.powi(4);
            1.3221 * (alpha2 * tf).powf(0.2)
        }
    };
    if !bw.is_finite() || bw < 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "Andrews AR(1) automatic HAC bandwidth produced invalid value {bw}"
        )));
    }
    Ok(bw)
}

/// Scale-invariant 1D Newey–West (1994) nonparametric plug-in bandwidth matching R `sandwich::NeweyWest`.
fn auto_bandwidth_newey_west_1d(c_norm: &[f64], kernel: HacKernel) -> SoResult<f64> {
    let t_len = c_norm.len();
    if t_len < 3 {
        return Err(SoError::InsufficientObservations {
            context: "AutoNeweyWest1994 requires at least 3 time periods".to_owned(),
            required: 3,
            actual: t_len,
        });
    }
    let tf = t_len as f64;
    let m_rate = match kernel {
        HacKernel::Bartlett => 2.0 / 9.0,
        HacKernel::Parzen => 4.0 / 25.0,
        HacKernel::QuadraticSpectral => 2.0 / 25.0,
    };
    let m_prelim_f = (4.0 * (tf / 100.0).powf(m_rate)).floor();
    let m_prelim = if m_prelim_f >= (t_len - 1) as f64 {
        t_len - 1
    } else {
        m_prelim_f.max(0.0) as usize
    };

    let sig0 = so_linalg::compensated_dot(c_norm, c_norm)? / tf;
    if !sig0.is_finite() {
        return Err(SoError::NumericalInstability(
            "Newey-West (1994) preliminary variance sig0 overflowed".to_owned(),
        ));
    }
    if sig0 == 0.0 {
        return Ok(0.0);
    }

    let mut s0_acc = NeumaierSum::new();
    s0_acc.add(sig0);
    let mut sq_acc = NeumaierSum::new();
    for lag in 1..=m_prelim {
        let sig_j = so_linalg::compensated_dot(&c_norm[lag..], &c_norm[..t_len - lag])? / tf;
        s0_acc.add(2.0 * sig_j);
        let j_f = lag as f64;
        match kernel {
            HacKernel::Bartlett => sq_acc.add(2.0 * j_f * sig_j),
            HacKernel::Parzen | HacKernel::QuadraticSpectral => {
                sq_acc.add(2.0 * j_f * j_f * sig_j);
            }
        }
    }
    let s0 = s0_acc.sum();
    if !s0.is_finite() || s0.abs() <= 1e-15 * sig0 {
        return Err(SoError::NumericalInstability(
            "Newey-West (1994) preliminary spectral sum s0 collapsed near zero".to_owned(),
        ));
    }
    let ratio = sq_acc.sum() / s0;
    let bw = match kernel {
        HacKernel::Bartlett => 1.1447 * (ratio * ratio * tf).cbrt(),
        HacKernel::Parzen => 2.6614 * (ratio * ratio * tf).powf(0.2),
        HacKernel::QuadraticSpectral => 1.3221 * (ratio * ratio * tf).powf(0.2),
    };
    if !bw.is_finite() || bw < 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "Newey-West (1994) automatic HAC bandwidth produced invalid value {bw}"
        )));
    }
    Ok(bw)
}

#[inline]
pub(crate) fn floor_cap_lag(bw: f64, max_possible: usize) -> usize {
    if bw >= max_possible as f64 {
        max_possible
    } else if bw <= 0.0 {
        0
    } else {
        bw.floor() as usize
    }
}

pub(crate) fn validate_hac_spec_for_periods(
    t_periods: usize,
    spec: HacSpec,
    mode_name: &str,
) -> SoResult<()> {
    if t_periods < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("{mode_name} requires at least 2 distinct time periods"),
            required: 2,
            actual: t_periods,
        });
    }
    match spec.bandwidth {
        HacBandwidth::FixedLags(l) => {
            if l >= t_periods {
                return Err(SoError::InvalidInput(format!(
                    "{mode_name} FixedLags requires 0 <= L < T (got L={l}, T={t_periods})"
                )));
            }
        }
        HacBandwidth::FixedBandwidth(bw) => {
            if !bw.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "bandwidth".to_owned(),
                    index: 0,
                });
            }
            if bw <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "{mode_name} FixedBandwidth requires finite bandwidth > 0, got {bw}"
                )));
            }
        }
        HacBandwidth::AutoAndrews1991 | HacBandwidth::AutoNeweyWest1994 => {
            if t_periods < 3 {
                return Err(SoError::InsufficientObservations {
                    context: format!(
                        "{mode_name} automatic bandwidth requires at least 3 distinct time periods"
                    ),
                    required: 3,
                    actual: t_periods,
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_hac_design_sample(
    sample: &SampleInner,
    spec: HacSpec,
    driscoll_kraay: bool,
) -> SoResult<usize> {
    let mode_name = if driscoll_kraay {
        "DriscollKraay"
    } else {
        "HAC"
    };
    let Some(ta) = sample.time_axis_index() else {
        return Err(SoError::InvalidInput(format!(
            "{mode_name} requires a root Sample with an attached TimeAxis"
        )));
    };
    if !driscoll_kraay && ta.has_duplicates {
        return Err(SoError::InvalidInput(
            "1D HAC rejected: root Sample TimeAxis contains duplicate timestamps; use InferenceVcov::DriscollKraay for panel or repeated cross-section time aggregation"
                .to_owned(),
        ));
    }
    let t_periods = ta.n_periods;
    if t_periods < 2 {
        return Err(SoError::InsufficientObservations {
            context: format!("{mode_name} requires at least 2 distinct time periods"),
            required: 2,
            actual: t_periods,
        });
    }
    if !ta.is_regular_distinct_grid {
        return Err(SoError::InvalidInput(format!(
            "{mode_name} requires a regular contiguous root TimeAxis with constant positive timestamp step"
        )));
    }
    validate_hac_spec_for_periods(t_periods, spec, mode_name)?;
    Ok(t_periods)
}

fn validate_hac_design(
    inner: &EstimateInner,
    spec: HacSpec,
    driscoll_kraay: bool,
) -> SoResult<usize> {
    validate_hac_design_sample(inner.sample(), spec, driscoll_kraay)
}

/// Compute the overflow- and underflow-checked Euclidean norm $\|x\|_2$ of `terms`.
///
/// Distinguishes confirmed exact zeros (all entries equal to `0.0`) from numerical
/// underflow (at least one nonzero entry whose norm collapses to `0.0`).
pub(crate) fn scaled_se_checked(terms: &[f64]) -> SoResult<f64> {
    let any_nonzero = terms.iter().any(|&x| x != 0.0);
    let se = l2_norm(terms);
    if !se.is_finite() {
        return Err(SoError::NumericalInstability(
            "standard error overflowed to a non-finite value".to_owned(),
        ));
    }
    if se == 0.0 && any_nonzero {
        return Err(SoError::NumericalInstability(
            "standard error underflowed to zero despite nonzero contributions".to_owned(),
        ));
    }
    Ok(se)
}

/// Validate that a set of participating leaves and their union support on `sample`
/// satisfy all design requirements for `vcov`. Returns the number of active primary
/// clusters on the union support when root cluster labels exist.
pub(crate) fn validate_design_leaves(
    sample: &SampleInner,
    leaves: &[LeafRecord],
    union_support: &Support,
    vcov: InferenceVcov,
) -> SoResult<Option<usize>> {
    if leaves.is_empty() {
        return Err(SoError::InvalidInput(
            "inference requires an estimate with at least one statistical leaf".to_owned(),
        ));
    }

    let union_clusters = sample.count_clusters_in_indices(union_support.iter_ones());
    match vcov {
        InferenceVcov::Hc0 => {}
        InferenceVcov::Cr0 => {
            if sample.clusters().is_none() {
                return Err(SoError::InvalidInput(
                    "CR0 variance requires cluster labels on the root Sample".to_owned(),
                ));
            }

            let mut first_uncertainty: Option<(&str, &str)> = None;
            for leaf_record in leaves {
                let leaf_label = leaf_record.label();
                if let Some(restriction) = leaf_record.cr0_restriction() {
                    match restriction.kind {
                        Cr0RestrictionKind::InsufficientIndependentClusters {
                            effective_clusters,
                        } => {
                            return Err(SoError::InsufficientObservations {
                                context: format!(
                                    "CR0 rejected for participating leaf `{leaf_label}`: {}",
                                    restriction.reason
                                ),
                                required: 2,
                                actual: effective_clusters,
                            });
                        }
                        Cr0RestrictionKind::NumericalUncertainty => {
                            if first_uncertainty.is_none() {
                                first_uncertainty = Some((leaf_label, restriction.reason.as_str()));
                            }
                        }
                    }
                }
                let leaf_clusters = leaf_record.active_clusters().unwrap_or(0);
                if leaf_clusters < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: format!(
                            "CR0 requires at least 2 active clusters for participating leaf `{leaf_label}`"
                        ),
                        required: 2,
                        actual: leaf_clusters,
                    });
                }
            }

            let active = union_clusters.unwrap_or(0);
            if active < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "CR0 requires at least 2 active clusters on active support".to_owned(),
                    required: 2,
                    actual: active,
                });
            }

            if let Some((leaf_label, reason)) = first_uncertainty {
                return Err(SoError::NumericalInstability(format!(
                    "CR0 rejected for participating leaf `{leaf_label}`: {reason}"
                )));
            }
        }
        InferenceVcov::TwoWayCluster => {
            if sample.clusters().is_none() || sample.second_clusters().is_none() {
                return Err(SoError::InvalidInput(
                    "TwoWayCluster variance requires both primary and second cluster axes on the root Sample"
                        .to_owned(),
                ));
            }

            let mut first_uncertainty: Option<(&str, &str)> = None;
            for leaf_record in leaves {
                let leaf_label = leaf_record.label();
                for restriction in [
                    leaf_record.cr0_restriction(),
                    leaf_record.second_cr0_restriction(),
                ]
                .into_iter()
                .flatten()
                {
                    match restriction.kind {
                        Cr0RestrictionKind::InsufficientIndependentClusters {
                            effective_clusters,
                        } => {
                            return Err(SoError::InsufficientObservations {
                                context: format!(
                                    "TwoWayCluster rejected for participating leaf `{leaf_label}`: {}",
                                    restriction.reason
                                ),
                                required: 2,
                                actual: effective_clusters,
                            });
                        }
                        Cr0RestrictionKind::NumericalUncertainty => {
                            if first_uncertainty.is_none() {
                                first_uncertainty = Some((leaf_label, restriction.reason.as_str()));
                            }
                        }
                    }
                }
                let leaf_c1 = leaf_record.active_clusters().unwrap_or(0);
                if leaf_c1 < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: format!(
                            "TwoWayCluster requires at least 2 active primary clusters for participating leaf `{leaf_label}`"
                        ),
                        required: 2,
                        actual: leaf_c1,
                    });
                }
                let leaf_c2 = leaf_record.active_second_clusters().unwrap_or(0);
                if leaf_c2 < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: format!(
                            "TwoWayCluster requires at least 2 active second-axis clusters for participating leaf `{leaf_label}`"
                        ),
                        required: 2,
                        actual: leaf_c2,
                    });
                }
            }

            let active1 = union_clusters.unwrap_or(0);
            if active1 < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "TwoWayCluster requires at least 2 active primary clusters on active support"
                        .to_owned(),
                    required: 2,
                    actual: active1,
                });
            }
            let active2 = sample
                .count_second_clusters_in_indices(union_support.iter_ones())
                .unwrap_or(0);
            if active2 < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "TwoWayCluster requires at least 2 active second-axis clusters on active support"
                        .to_owned(),
                    required: 2,
                    actual: active2,
                });
            }

            if let Some((leaf_label, reason)) = first_uncertainty {
                return Err(SoError::NumericalInstability(format!(
                    "TwoWayCluster rejected for participating leaf `{leaf_label}`: {reason}"
                )));
            }
        }
        InferenceVcov::Hac(spec) => {
            let _ = validate_hac_design_sample(sample, spec, false)?;
        }
        InferenceVcov::DriscollKraay(spec) => {
            let _ = validate_hac_design_sample(sample, spec, true)?;
        }
    }

    Ok(union_clusters)
}

/// Validate that `inner` has at least one statistical leaf and satisfies all design
/// requirements for `vcov`. Returns the number of active clusters on the union support
/// when root cluster labels exist.
pub(crate) fn validate_design_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
) -> SoResult<Option<usize>> {
    validate_design_leaves(inner.sample(), inner.leaves(), inner.support(), vcov)
}

/// L1-resident tile width for streaming multi-lag HAC reductions.
pub(crate) const HAC_STREAM_BLOCK: usize = 256;

/// Maximum lag count eligible for zero-heap L1-tiled streaming autocovariance accumulation.
pub(crate) const HAC_STREAM_MAX_LAG: usize = 64;

/// Resolve `(bandwidth, max_lag)` directly without scanning data when `spec.bandwidth` is
/// fixed (`FixedLags` or `FixedBandwidth`); returns `None` for automatic bandwidth rules.
#[inline]
pub(crate) fn fixed_hac_bandwidth_and_lag(t_periods: usize, spec: HacSpec) -> Option<(f64, usize)> {
    match spec.bandwidth {
        HacBandwidth::FixedLags(0) => Some((0.0, 0)),
        HacBandwidth::FixedLags(lags) => match spec.kernel {
            HacKernel::Bartlett | HacKernel::Parzen => Some(((lags + 1) as f64, lags)),
            HacKernel::QuadraticSpectral => Some((lags as f64, t_periods - 1)),
        },
        HacBandwidth::FixedBandwidth(bw) => {
            let max_lag = match spec.kernel {
                HacKernel::QuadraticSpectral => t_periods - 1,
                HacKernel::Bartlett | HacKernel::Parzen => floor_cap_lag(bw, t_periods - 1),
            };
            Some((bw, max_lag))
        }
        HacBandwidth::AutoAndrews1991 | HacBandwidth::AutoNeweyWest1994 => None,
    }
}

#[inline]
fn dot4_self(cur: &[f64]) -> f64 {
    let (chunks, rem) = cur.as_chunks::<4>();
    let mut a = [0.0_f64; 4];
    for &[c0, c1, c2, c3] in chunks {
        a[0] += c0 * c0;
        a[1] += c1 * c1;
        a[2] += c2 * c2;
        a[3] += c3 * c3;
    }
    let mut s = (a[0] + a[1]) + (a[2] + a[3]);
    for &c in rem {
        s += c * c;
    }
    s
}

#[inline]
fn dot4_single(cur: &[f64], p0: &[f64]) -> f64 {
    let (c_chunks, c_rem) = cur.as_chunks::<4>();
    let (q0_chunks, q0_rem) = p0.as_chunks::<4>();
    let mut a0 = [0.0_f64; 4];
    for (&[c0, c1, c2, c3], &[x0, x1, x2, x3]) in c_chunks.iter().zip(q0_chunks) {
        a0[0] += c0 * x0;
        a0[1] += c1 * x1;
        a0[2] += c2 * x2;
        a0[3] += c3 * x3;
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    for (&c, &x) in c_rem.iter().zip(q0_rem) {
        s0 += c * x;
    }
    s0
}

#[inline]
fn dot4_pair(cur: &[f64], p0: &[f64], p1: &[f64]) -> [f64; 2] {
    let (c_chunks, c_rem) = cur.as_chunks::<4>();
    let (q0_chunks, q0_rem) = p0.as_chunks::<4>();
    let (q1_chunks, q1_rem) = p1.as_chunks::<4>();
    let mut a0 = [0.0_f64; 4];
    let mut a1 = [0.0_f64; 4];
    for ((&[c0, c1, c2, c3], &[x0, x1, x2, x3]), &[y0, y1, y2, y3]) in
        c_chunks.iter().zip(q0_chunks).zip(q1_chunks)
    {
        a0[0] += c0 * x0;
        a0[1] += c1 * x1;
        a0[2] += c2 * x2;
        a0[3] += c3 * x3;

        a1[0] += c0 * y0;
        a1[1] += c1 * y1;
        a1[2] += c2 * y2;
        a1[3] += c3 * y3;
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    for ((&c, &x), &y) in c_rem.iter().zip(q0_rem).zip(q1_rem) {
        s0 += c * x;
        s1 += c * y;
    }
    [s0, s1]
}

#[inline]
fn dot4_triple(cur: &[f64], p0: &[f64], p1: &[f64], p2: &[f64]) -> [f64; 3] {
    let (c_chunks, c_rem) = cur.as_chunks::<4>();
    let (q0_chunks, q0_rem) = p0.as_chunks::<4>();
    let (q1_chunks, q1_rem) = p1.as_chunks::<4>();
    let (q2_chunks, q2_rem) = p2.as_chunks::<4>();
    let mut a0 = [0.0_f64; 4];
    let mut a1 = [0.0_f64; 4];
    let mut a2 = [0.0_f64; 4];
    for (((&[c0, c1, c2, c3], &[x0, x1, x2, x3]), &[y0, y1, y2, y3]), &[z0, z1, z2, z3]) in
        c_chunks.iter().zip(q0_chunks).zip(q1_chunks).zip(q2_chunks)
    {
        a0[0] += c0 * x0;
        a0[1] += c1 * x1;
        a0[2] += c2 * x2;
        a0[3] += c3 * x3;

        a1[0] += c0 * y0;
        a1[1] += c1 * y1;
        a1[2] += c2 * y2;
        a1[3] += c3 * y3;

        a2[0] += c0 * z0;
        a2[1] += c1 * z1;
        a2[2] += c2 * z2;
        a2[3] += c3 * z3;
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    for (((&c, &x), &y), &z) in c_rem.iter().zip(q0_rem).zip(q1_rem).zip(q2_rem) {
        s0 += c * x;
        s1 += c * y;
        s2 += c * z;
    }
    [s0, s1, s2]
}

#[inline]
fn dot4_quad(cur: &[f64], p0: &[f64], p1: &[f64], p2: &[f64], p3: &[f64]) -> [f64; 4] {
    let (c_chunks, c_rem) = cur.as_chunks::<4>();
    let (q0_chunks, q0_rem) = p0.as_chunks::<4>();
    let (q1_chunks, q1_rem) = p1.as_chunks::<4>();
    let (q2_chunks, q2_rem) = p2.as_chunks::<4>();
    let (q3_chunks, q3_rem) = p3.as_chunks::<4>();
    let mut a0 = [0.0_f64; 4];
    let mut a1 = [0.0_f64; 4];
    let mut a2 = [0.0_f64; 4];
    let mut a3 = [0.0_f64; 4];
    for (
        (((&[c0, c1, c2, c3], &[x0, x1, x2, x3]), &[y0, y1, y2, y3]), &[z0, z1, z2, z3]),
        &[w0, w1, w2, w3],
    ) in c_chunks
        .iter()
        .zip(q0_chunks)
        .zip(q1_chunks)
        .zip(q2_chunks)
        .zip(q3_chunks)
    {
        a0[0] += c0 * x0;
        a0[1] += c1 * x1;
        a0[2] += c2 * x2;
        a0[3] += c3 * x3;

        a1[0] += c0 * y0;
        a1[1] += c1 * y1;
        a1[2] += c2 * y2;
        a1[3] += c3 * y3;

        a2[0] += c0 * z0;
        a2[1] += c1 * z1;
        a2[2] += c2 * z2;
        a2[3] += c3 * z3;

        a3[0] += c0 * w0;
        a3[1] += c1 * w1;
        a3[2] += c2 * w2;
        a3[3] += c3 * w3;
    }
    let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
    let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
    let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
    let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
    for ((((&c, &x), &y), &z), &w) in c_rem.iter().zip(q0_rem).zip(q1_rem).zip(q2_rem).zip(q3_rem) {
        s0 += c * x;
        s1 += c * y;
        s2 += c * z;
        s3 += c * w;
    }
    [s0, s1, s2, s3]
}

fn dot_blocked_self(a: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    let mut pos = 0usize;
    let n = a.len();
    while pos < n {
        let end = (pos + HAC_STREAM_BLOCK).min(n);
        acc.add(dot4_self(&a[pos..end]));
        pos = end;
    }
    acc.sum()
}

fn dot_blocked_single(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    let mut pos = 0usize;
    let n = a.len();
    while pos < n {
        let end = (pos + HAC_STREAM_BLOCK).min(n);
        acc.add(dot4_single(&a[pos..end], &b[pos..end]));
        pos = end;
    }
    acc.sum()
}

fn dot_blocked_quad(cur: &[f64], p0: &[f64], p1: &[f64], p2: &[f64], p3: &[f64]) -> [f64; 4] {
    let mut acc0 = NeumaierSum::new();
    let mut acc1 = NeumaierSum::new();
    let mut acc2 = NeumaierSum::new();
    let mut acc3 = NeumaierSum::new();
    let mut pos = 0usize;
    let n = cur.len();
    while pos < n {
        let end = (pos + HAC_STREAM_BLOCK).min(n);
        let [d0, d1, d2, d3] = dot4_quad(
            &cur[pos..end],
            &p0[pos..end],
            &p1[pos..end],
            &p2[pos..end],
            &p3[pos..end],
        );
        acc0.add(d0);
        acc1.add(d1);
        acc2.add(d2);
        acc3.add(d3);
        pos = end;
    }
    [acc0.sum(), acc1.sum(), acc2.sum(), acc3.sum()]
}

/// Zero-heap L1-blocked streaming lag-0 variance/SE reduction over equilibrated tiles
/// (`|u_t| <= 1.0`). Because all squared terms are non-negative, there is zero cancellation.
pub(crate) fn reduce_hac_1d_streaming_l0<F>(
    t_periods: usize,
    scale: f64,
    mut fill_tile: F,
) -> SoResult<f64>
where
    F: FnMut(usize, &mut [f64]),
{
    let mut tile = [0.0_f64; HAC_STREAM_BLOCK];
    let mut acc = NeumaierSum::new();
    let mut start = 0usize;
    while start < t_periods {
        let len = (t_periods - start).min(HAC_STREAM_BLOCK);
        let cur = &mut tile[..len];
        fill_tile(start, cur);
        acc.add(dot4_self(cur));
        start += len;
    }
    let v_norm = acc.sum();
    if !v_norm.is_finite() || v_norm <= 0.0 {
        return Err(SoError::NumericalInstability(
            "HAC variance evaluated to non-positive or non-finite value".to_owned(),
        ));
    }
    let se = scale * v_norm.sqrt();
    if !se.is_finite() || se == 0.0 {
        return Err(SoError::NumericalInstability(
            "HAC standard error overflowed or underflowed to non-finite/zero value".to_owned(),
        ));
    }
    Ok(se)
}

/// Zero-heap L1-blocked streaming 1D HAC standard-error reduction over equilibrated tiles
/// (`|u_t| <= 1.0`, `1 <= max_lag <= HAC_STREAM_MAX_LAG`, `bw > 0.0`).
///
/// Accumulates all `0..=eff_max_lag` autocovariances simultaneously inside a 2.5 KB L1-resident
/// stack tile using 4-lag-grouped pure `*`/`+` kernels with per-block `NeumaierSum` reduction.
/// Returns `Ok(None)` whenever cancellation or non-positive LRV triggers exact `compensated_dot`
/// replay (`v_norm < 0.05 * (1.0 + sum_abs_w) * gamma_0`).
pub(crate) fn reduce_hac_1d_streaming<F>(
    t_periods: usize,
    scale: f64,
    kernel: HacKernel,
    bw: f64,
    max_lag: usize,
    mut fill_tile: F,
) -> SoResult<Option<f64>>
where
    F: FnMut(usize, &mut [f64]),
{
    if max_lag == 0 || max_lag > HAC_STREAM_MAX_LAG || bw <= 0.0 {
        return Ok(None);
    }

    let mut weights = [0.0_f64; HAC_STREAM_MAX_LAG];
    let mut sum_abs_w = 0.0_f64;
    let mut eff_max_lag = 0usize;
    for (idx, w_slot) in weights[..max_lag].iter_mut().enumerate() {
        let lag = idx + 1;
        let w = 2.0 * hac_kernel_weight(kernel, (lag as f64) / bw);
        if w != 0.0 {
            *w_slot = w;
            sum_abs_w += w.abs();
            eff_max_lag = lag;
        }
    }
    if eff_max_lag == 0 {
        return reduce_hac_1d_streaming_l0(t_periods, scale, fill_tile).map(Some);
    }

    let mut tile = [0.0_f64; HAC_STREAM_BLOCK + HAC_STREAM_MAX_LAG];
    let mut gamma_acc = [NeumaierSum::new(); HAC_STREAM_MAX_LAG + 1];
    let n_lags_total = eff_max_lag + 1;

    let mut start = 0usize;
    while start < t_periods {
        let len = (t_periods - start).min(HAC_STREAM_BLOCK);
        fill_tile(start, &mut tile[eff_max_lag..eff_max_lag + len]);
        let cur = &tile[eff_max_lag..eff_max_lag + len];

        let mut lag = 0usize;
        while lag + 4 <= n_lags_total {
            let off0 = eff_max_lag - lag;
            let p0 = &tile[off0..off0 + len];
            let p1 = &tile[off0 - 1..off0 - 1 + len];
            let p2 = &tile[off0 - 2..off0 - 2 + len];
            let p3 = &tile[off0 - 3..off0 - 3 + len];
            let [d0, d1, d2, d3] = dot4_quad(cur, p0, p1, p2, p3);
            gamma_acc[lag].add(d0);
            gamma_acc[lag + 1].add(d1);
            gamma_acc[lag + 2].add(d2);
            gamma_acc[lag + 3].add(d3);
            lag += 4;
        }
        match n_lags_total - lag {
            3 => {
                let off0 = eff_max_lag - lag;
                let p0 = &tile[off0..off0 + len];
                let p1 = &tile[off0 - 1..off0 - 1 + len];
                let p2 = &tile[off0 - 2..off0 - 2 + len];
                let [d0, d1, d2] = dot4_triple(cur, p0, p1, p2);
                gamma_acc[lag].add(d0);
                gamma_acc[lag + 1].add(d1);
                gamma_acc[lag + 2].add(d2);
            }
            2 => {
                let off0 = eff_max_lag - lag;
                let p0 = &tile[off0..off0 + len];
                let p1 = &tile[off0 - 1..off0 - 1 + len];
                let [d0, d1] = dot4_pair(cur, p0, p1);
                gamma_acc[lag].add(d0);
                gamma_acc[lag + 1].add(d1);
            }
            1 => {
                let off0 = eff_max_lag - lag;
                let p0 = &tile[off0..off0 + len];
                gamma_acc[lag].add(dot4_single(cur, p0));
            }
            _ => {}
        }

        start += len;
        if start < t_periods {
            // Retain trailing `eff_max_lag` normalized entries as prefix for next tile.
            tile.copy_within(len..len + eff_max_lag, 0);
        }
    }

    let gamma_0 = gamma_acc[0].sum();
    let mut v_acc = NeumaierSum::new();
    v_acc.add(gamma_0);
    for (&w, acc) in weights[..eff_max_lag]
        .iter()
        .zip(&gamma_acc[1..=eff_max_lag])
    {
        if w != 0.0 {
            v_acc.add(w * acc.sum());
        }
    }
    let v_norm = v_acc.sum();
    if !gamma_0.is_finite()
        || gamma_0 <= 0.0
        || !v_norm.is_finite()
        || v_norm < 0.05 * (1.0 + sum_abs_w) * gamma_0
    {
        return Ok(None);
    }

    let se = scale * v_norm.sqrt();
    if !se.is_finite() || se == 0.0 {
        return Err(SoError::NumericalInstability(
            "HAC standard error overflowed or underflowed to non-finite/zero value".to_owned(),
        ));
    }
    Ok(Some(se))
}

/// Fast blocked 4-lag HAC reduction for `max_lag > HAC_STREAM_MAX_LAG` (including full-lag
/// Bochner PSD `QuadraticSpectral` over `1..=T-1`), returning `Ok(None)` to trigger exact
/// `compensated_dot` replay on any near-cancelling or non-positive LRV.
fn reduce_hac_1d_normalized_fast_large(
    norm_buf: &[f64],
    scale: f64,
    kernel: HacKernel,
    bw: f64,
    max_lag: usize,
) -> SoResult<Option<f64>> {
    let t_periods = norm_buf.len();
    let gamma_0 = dot_blocked_self(norm_buf);
    if !gamma_0.is_finite() || gamma_0 <= 0.0 {
        return Ok(None);
    }

    let mut v_acc = NeumaierSum::new();
    v_acc.add(gamma_0);
    let mut sum_abs_w = 0.0_f64;

    let mut lag = 1usize;
    while lag + 3 <= max_lag {
        let w0 = 2.0 * hac_kernel_weight(kernel, (lag as f64) / bw);
        let w1 = 2.0 * hac_kernel_weight(kernel, ((lag + 1) as f64) / bw);
        let w2 = 2.0 * hac_kernel_weight(kernel, ((lag + 2) as f64) / bw);
        let w3 = 2.0 * hac_kernel_weight(kernel, ((lag + 3) as f64) / bw);
        if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
            lag += 4;
            continue;
        }
        let common = t_periods - (lag + 3);
        let [mut g0, mut g1, mut g2, g3] = dot_blocked_quad(
            &norm_buf[lag + 3..],
            &norm_buf[3..3 + common],
            &norm_buf[2..2 + common],
            &norm_buf[1..1 + common],
            &norm_buf[..common],
        );
        let n0 = norm_buf[0];
        let n1 = norm_buf[1];
        let n2 = norm_buf[2];
        let xl0 = norm_buf[lag];
        let xl1 = norm_buf[lag + 1];
        let xl2 = norm_buf[lag + 2];
        g0 += xl0 * n0 + xl1 * n1 + xl2 * n2;
        g1 += xl1 * n0 + xl2 * n1;
        g2 += xl2 * n0;

        if w0 != 0.0 {
            v_acc.add(w0 * g0);
            sum_abs_w += w0.abs();
        }
        if w1 != 0.0 {
            v_acc.add(w1 * g1);
            sum_abs_w += w1.abs();
        }
        if w2 != 0.0 {
            v_acc.add(w2 * g2);
            sum_abs_w += w2.abs();
        }
        if w3 != 0.0 {
            v_acc.add(w3 * g3);
            sum_abs_w += w3.abs();
        }
        lag += 4;
    }
    while lag <= max_lag {
        let w = 2.0 * hac_kernel_weight(kernel, (lag as f64) / bw);
        if w != 0.0 {
            let g = dot_blocked_single(&norm_buf[lag..], &norm_buf[..t_periods - lag]);
            v_acc.add(w * g);
            sum_abs_w += w.abs();
        }
        lag += 1;
    }

    let v_norm = v_acc.sum();
    if !v_norm.is_finite() || v_norm < 0.05 * (1.0 + sum_abs_w) * gamma_0 {
        return Ok(None);
    }
    let se = scale * v_norm.sqrt();
    if !se.is_finite() || se == 0.0 {
        return Err(SoError::NumericalInstability(
            "HAC standard error overflowed or underflowed to non-finite/zero value".to_owned(),
        ));
    }
    Ok(Some(se))
}

/// Exact compensated-dot 1D HAC evaluation over an already-equilibrated slice `norm_buf`.
/// Used as the exact fallback whenever fast streaming/blocked paths encounter cancellation.
pub(crate) fn reduce_hac_1d_normalized_exact(
    norm_buf: &[f64],
    scale: f64,
    kernel: HacKernel,
    bw: f64,
    max_lag: usize,
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = norm_buf.len();
    if max_lag == 0 || bw <= 0.0 {
        let v_norm = so_linalg::compensated_dot(norm_buf, norm_buf)?;
        if !v_norm.is_finite() || v_norm <= 0.0 {
            return Err(SoError::NumericalInstability(
                "HAC variance evaluated to non-positive or non-finite value".to_owned(),
            ));
        }
        let se = scale * v_norm.sqrt();
        if !se.is_finite() || se == 0.0 {
            return Err(SoError::NumericalInstability(
                "HAC standard error overflowed or underflowed to non-finite/zero value".to_owned(),
            ));
        }
        return Ok((
            se,
            HacReductionMeta {
                time_periods: t_periods,
                resolved_bandwidth: bw,
                resolved_max_lag: 0,
            },
        ));
    }

    let mut v_acc = NeumaierSum::new();
    v_acc.add(so_linalg::compensated_dot(norm_buf, norm_buf)?);
    for lag in 1..=max_lag {
        let w = hac_kernel_weight(kernel, (lag as f64) / bw);
        if w == 0.0 {
            continue;
        }
        let gamma_l = so_linalg::compensated_dot(&norm_buf[lag..], &norm_buf[..t_periods - lag])?;
        v_acc.add(2.0 * w * gamma_l);
    }
    let v_norm = v_acc.sum();
    if !v_norm.is_finite() || v_norm <= 0.0 {
        return Err(SoError::NumericalInstability(format!(
            "HAC long-run variance evaluated to non-positive value {v_norm:.6e} despite nonzero contributions"
        )));
    }
    let se = scale * v_norm.sqrt();
    if !se.is_finite() || se == 0.0 {
        return Err(SoError::NumericalInstability(
            "HAC standard error overflowed or underflowed to non-finite/zero value".to_owned(),
        ));
    }
    Ok((
        se,
        HacReductionMeta {
            time_periods: t_periods,
            resolved_bandwidth: bw,
            resolved_max_lag: max_lag,
        },
    ))
}

/// Core 1D HAC standard-error reduction on an already-equilibrated slice `norm_buf`
/// representing `series[t] = scale * norm_buf[t]` with `scale > 0`.
pub(crate) fn reduce_hac_1d_normalized(
    norm_buf: &[f64],
    scale: f64,
    spec: HacSpec,
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = norm_buf.len();
    let (bw, max_lag) = if let Some(pair) = fixed_hac_bandwidth_and_lag(t_periods, spec) {
        pair
    } else {
        match spec.bandwidth {
            HacBandwidth::AutoAndrews1991 => {
                let bw = auto_bandwidth_andrews_1d(norm_buf, spec.kernel)?;
                if bw <= 0.0 {
                    (0.0, 0)
                } else {
                    let max_lag = match spec.kernel {
                        HacKernel::QuadraticSpectral => t_periods - 1,
                        HacKernel::Bartlett | HacKernel::Parzen => floor_cap_lag(bw, t_periods - 1),
                    };
                    (bw, max_lag)
                }
            }
            HacBandwidth::AutoNeweyWest1994 => {
                let bw_raw = auto_bandwidth_newey_west_1d(norm_buf, spec.kernel)?;
                match spec.kernel {
                    HacKernel::Bartlett => {
                        let lags_nw = floor_cap_lag(bw_raw, t_periods - 1);
                        if lags_nw == 0 {
                            (0.0, 0)
                        } else {
                            ((lags_nw + 1) as f64, lags_nw)
                        }
                    }
                    HacKernel::Parzen => {
                        if bw_raw <= 0.0 {
                            (0.0, 0)
                        } else {
                            (bw_raw, floor_cap_lag(bw_raw, t_periods - 1))
                        }
                    }
                    HacKernel::QuadraticSpectral => {
                        if bw_raw <= 0.0 {
                            (0.0, 0)
                        } else {
                            (bw_raw, t_periods - 1)
                        }
                    }
                }
            }
            HacBandwidth::FixedLags(_) | HacBandwidth::FixedBandwidth(_) => (0.0, 0),
        }
    };

    if max_lag == 0 || bw <= 0.0 {
        let v_norm = dot_blocked_self(norm_buf);
        if v_norm.is_finite() && v_norm > 0.0 {
            let se = scale * v_norm.sqrt();
            if !se.is_finite() || se == 0.0 {
                return Err(SoError::NumericalInstability(
                    "HAC standard error overflowed or underflowed to non-finite/zero value"
                        .to_owned(),
                ));
            }
            return Ok((
                se,
                HacReductionMeta {
                    time_periods: t_periods,
                    resolved_bandwidth: bw,
                    resolved_max_lag: 0,
                },
            ));
        }
        return reduce_hac_1d_normalized_exact(norm_buf, scale, spec.kernel, bw, 0);
    }

    let fast_se = if max_lag <= HAC_STREAM_MAX_LAG {
        reduce_hac_1d_streaming(t_periods, scale, spec.kernel, bw, max_lag, |start, dst| {
            let len = dst.len();
            dst.copy_from_slice(&norm_buf[start..start + len]);
        })?
    } else {
        reduce_hac_1d_normalized_fast_large(norm_buf, scale, spec.kernel, bw, max_lag)?
    };
    if let Some(se) = fast_se {
        return Ok((
            se,
            HacReductionMeta {
                time_periods: t_periods,
                resolved_bandwidth: bw,
                resolved_max_lag: max_lag,
            },
        ));
    }
    reduce_hac_1d_normalized_exact(norm_buf, scale, spec.kernel, bw, max_lag)
}

/// Branchless 4-wide finiteness validation and `max_abs` scan for 1D HAC contribution slices.
fn scan_hac_max_abs(series: &[f64]) -> SoResult<f64> {
    let (chunks, rem) = series.as_chunks::<4>();
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    let mut ok0 = true;
    let mut ok1 = true;
    let mut ok2 = true;
    let mut ok3 = true;
    for &[a, b, c, d] in chunks {
        let aa = a.abs();
        let bb = b.abs();
        let cc = c.abs();
        let dd = d.abs();
        ok0 &= aa.is_finite();
        ok1 &= bb.is_finite();
        ok2 &= cc.is_finite();
        ok3 &= dd.is_finite();
        if aa > m0 {
            m0 = aa;
        }
        if bb > m1 {
            m1 = bb;
        }
        if cc > m2 {
            m2 = cc;
        }
        if dd > m3 {
            m3 = dd;
        }
    }
    let mut max_abs = m0.max(m1).max(m2.max(m3));
    let mut ok = ok0 & ok1 & ok2 & ok3;
    for &v in rem {
        let av = v.abs();
        ok &= av.is_finite();
        if av > max_abs {
            max_abs = av;
        }
    }
    if !ok {
        return Err(SoError::NumericalInstability(
            "HAC calendar contribution series contains non-finite value".to_owned(),
        ));
    }
    Ok(max_abs)
}

/// Shared 1D HAC variance/SE reduction over a regularly-spaced contribution slice `series`,
/// streaming directly in L1 tiles with zero heap allocation on fixed-lag/fixed-bandwidth specs
/// (`max_lag <= HAC_STREAM_MAX_LAG`) and using `norm_buf_scratch` only when full-series
/// normalization is required (auto-bandwidth, large lags, or exact cancellation replay).
fn reduce_hac_1d_direct(
    series: &[f64],
    spec: HacSpec,
    norm_buf_scratch: &mut Vec<f64>,
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = series.len();
    let max_abs = scan_hac_max_abs(series)?;
    if max_abs == 0.0 {
        return Ok((
            0.0,
            HacReductionMeta {
                time_periods: t_periods,
                resolved_bandwidth: 0.0,
                resolved_max_lag: 0,
            },
        ));
    }

    // Fast 0-ULP path for FixedLags(0): matches HC0 (1D) and one-way time CR0 (panel) bit-for-bit.
    if let HacBandwidth::FixedLags(0) = spec.bandwidth {
        let se = scaled_se_checked(series)?;
        return Ok((
            se,
            HacReductionMeta {
                time_periods: t_periods,
                resolved_bandwidth: 0.0,
                resolved_max_lag: 0,
            },
        ));
    }

    // Exact 0-ULP power-of-two equilibration eliminates overflow/underflow across 2^-1074..f64::MAX.
    // Guard against subnormal `scale` where `1.0 / scale` overflows `f64::MAX` (> 2^1023).
    let scale = exact_pow2_scale(max_abs);

    // Zero-heap L1-blocked streaming fast path for fixed bandwidth/lags with `max_lag <= 64`.
    if let Some((bw, max_lag)) = fixed_hac_bandwidth_and_lag(t_periods, spec)
        && max_lag <= HAC_STREAM_MAX_LAG
    {
        if max_lag == 0 || bw <= 0.0 {
            let se = if scale >= f64::MIN_POSITIVE {
                let inv_scale = 1.0 / scale;
                reduce_hac_1d_streaming_l0(t_periods, scale, |start, dst| {
                    let src_slice = &series[start..start + dst.len()];
                    for (slot, &src) in dst.iter_mut().zip(src_slice) {
                        *slot = src * inv_scale;
                    }
                })?
            } else {
                reduce_hac_1d_streaming_l0(t_periods, scale, |start, dst| {
                    let src_slice = &series[start..start + dst.len()];
                    for (slot, &src) in dst.iter_mut().zip(src_slice) {
                        *slot = src / scale;
                    }
                })?
            };
            return Ok((
                se,
                HacReductionMeta {
                    time_periods: t_periods,
                    resolved_bandwidth: bw,
                    resolved_max_lag: 0,
                },
            ));
        }

        let streamed = if scale >= f64::MIN_POSITIVE {
            let inv_scale = 1.0 / scale;
            reduce_hac_1d_streaming(t_periods, scale, spec.kernel, bw, max_lag, |start, dst| {
                let src_slice = &series[start..start + dst.len()];
                for (slot, &src) in dst.iter_mut().zip(src_slice) {
                    *slot = src * inv_scale;
                }
            })?
        } else {
            reduce_hac_1d_streaming(t_periods, scale, spec.kernel, bw, max_lag, |start, dst| {
                let src_slice = &series[start..start + dst.len()];
                for (slot, &src) in dst.iter_mut().zip(src_slice) {
                    *slot = src / scale;
                }
            })?
        };
        if let Some(se) = streamed {
            return Ok((
                se,
                HacReductionMeta {
                    time_periods: t_periods,
                    resolved_bandwidth: bw,
                    resolved_max_lag: max_lag,
                },
            ));
        }
        // Cancellation fallback: materialize normalized slice once and run exact compensated replay.
        if norm_buf_scratch.len() != t_periods {
            norm_buf_scratch.resize(t_periods, 0.0);
        }
        equilibrate_slice(series, scale, norm_buf_scratch);
        return reduce_hac_1d_normalized_exact(norm_buf_scratch, scale, spec.kernel, bw, max_lag);
    }

    if norm_buf_scratch.len() != t_periods {
        norm_buf_scratch.resize(t_periods, 0.0);
    }
    equilibrate_slice(series, scale, norm_buf_scratch);
    reduce_hac_1d_normalized(norm_buf_scratch, scale, spec)
}

#[inline]
fn equilibrate_slice(series: &[f64], scale: f64, norm_buf: &mut [f64]) {
    if scale >= f64::MIN_POSITIVE {
        let inv_scale = 1.0 / scale;
        for (dst, &src) in norm_buf.iter_mut().zip(series.iter()) {
            *dst = src * inv_scale;
        }
    } else {
        for (dst, &src) in norm_buf.iter_mut().zip(series.iter()) {
            *dst = src / scale;
        }
    }
}

fn reduce_hac_se_with_meta(
    inner: &EstimateInner,
    spec: HacSpec,
    driscoll_kraay: bool,
    scratch: &mut ClusterScratch,
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = validate_hac_design(inner, spec, driscoll_kraay)?;
    let Some(ta) = inner.sample().time_axis_index() else {
        return Err(SoError::InvalidInput(
            "HAC requires a root Sample with an attached TimeAxis".to_owned(),
        ));
    };

    let contrib = inner.contributions();
    if driscoll_kraay && ta.has_duplicates {
        if scratch.sums.len() != t_periods {
            scratch.sums.resize(t_periods, 0.0);
        }
        if scratch.comp.len() != t_periods {
            scratch
                .comp
                .resize(t_periods, so_linalg::NeumaierSum::new());
        }
        let Some(codes) = ta.period_codes.as_deref() else {
            return Err(SoError::InvalidInput(
                "DriscollKraay requires period codes for duplicate timestamps".to_owned(),
            ));
        };
        group_sum_slice_coded_into(contrib, codes, &mut scratch.sums, &mut scratch.comp)?;
        reduce_hac_1d_direct(&scratch.sums, spec, &mut scratch.norm_buf)
    } else if let Some(order) = ta.sorted_root_order.as_deref() {
        if scratch.sums.len() != t_periods {
            scratch.sums.resize(t_periods, 0.0);
        }
        for (t, &root_idx) in order.iter().enumerate() {
            scratch.sums[t] = contrib[root_idx];
        }
        reduce_hac_1d_direct(&scratch.sums, spec, &mut scratch.norm_buf)
    } else {
        reduce_hac_1d_direct(contrib, spec, &mut scratch.norm_buf)
    }
}

/// Exact cancellation-protected 1D Cameron–Gelbach–Miller (2011) two-way cluster reduction:
/// $V_{12} = V_1 + V_2 - V_{1 \cap 2}$ evaluated via power-of-two equilibration and a single
/// 2176-bit `neumaier_sum` superaccumulator over all `two_prod` limbs so nested clusters
/// ($c_1 \subset c_2 \implies S^{(12)} \equiv S^{(1)}$) cancel to exact 0 ULP.
fn reduce_two_way_cluster_1d(
    contrib: &[f64],
    sample: &SampleInner,
    policy: TwoWayPsdPolicy,
    scratch: &mut ClusterScratch,
) -> SoResult<(f64, TwoWayReductionMeta)> {
    let Some(c1) = sample.clusters() else {
        return Err(SoError::InvalidInput(
            "TwoWayCluster variance requires primary cluster labels on the root Sample".to_owned(),
        ));
    };
    let Some(c2) = sample.second_clusters() else {
        return Err(SoError::InvalidInput(
            "TwoWayCluster variance requires second cluster labels on the root Sample".to_owned(),
        ));
    };
    let Some(c12) = sample.cluster_intersections() else {
        return Err(SoError::InvalidInput(
            "TwoWayCluster variance requires cluster intersection codes on the root Sample"
                .to_owned(),
        ));
    };

    let g1 = c1.n_clusters;
    let g2 = c2.n_clusters;
    let g12 = c12.n_clusters;

    // Exact 0-ULP nested-cluster short-circuit:
    // Because c12 = (c1, c2), g12 == g1 iff c1 refines c2 (so S_1^2 - S_12^2 === 0 identically),
    // and g12 == g2 iff c2 refines c1 (so S_2^2 - S_12^2 === 0 identically).
    if g12 == g1 || g12 == g2 {
        let surviving = if g12 == g1 { c2 } else { c1 };
        let g = surviving.n_clusters;
        if scratch.sums.len() != g {
            scratch.sums.resize(g, 0.0);
        }
        if scratch.comp.len() < g {
            scratch.comp.resize(g, so_linalg::NeumaierSum::new());
        }
        group_sum_slice_coded_into(
            contrib,
            &surviving.codes,
            &mut scratch.sums,
            &mut scratch.comp[..g],
        )?;
        let se = l2_norm(&scratch.sums);
        if !se.is_finite() {
            return Err(SoError::NumericalInstability(
                "TwoWayCluster nested-cluster standard error overflowed".to_owned(),
            ));
        }
        return Ok((
            se,
            TwoWayReductionMeta {
                raw_var: se * se,
                was_clipped: false,
            },
        ));
    }

    let max_g = g1.max(g2).max(g12);

    if scratch.sums.len() != g1 {
        scratch.sums.resize(g1, 0.0);
    }
    if scratch.sums2.len() != g2 {
        scratch.sums2.resize(g2, 0.0);
    }
    if scratch.sums12.len() != g12 {
        scratch.sums12.resize(g12, 0.0);
    }

    // Fast fused single-pass scatter over all 3 axes with strict conditioning and CGM
    // cancellation guards; falls back to exact Neumaier + two_prod replay whenever needed.
    if contrib.len() == c1.codes.len()
        && contrib.len() == c2.codes.len()
        && contrib.len() == c12.codes.len()
    {
        scratch.sums.fill(0.0);
        scratch.sums2.fill(0.0);
        scratch.sums12.fill(0.0);

        let mut col_abs_sum = 0.0_f64;
        let mut col_max_abs = 0.0_f64;
        let s1 = &mut scratch.sums[..g1];
        let s2 = &mut scratch.sums2[..g2];
        let s12 = &mut scratch.sums12[..g12];

        for (((&v, &i1), &i2), &i12) in contrib
            .iter()
            .zip(c1.codes.iter())
            .zip(c2.codes.iter())
            .zip(c12.codes.iter())
        {
            let av = v.abs();
            col_abs_sum += av;
            if av > col_max_abs {
                col_max_abs = av;
            }
            if i1 < g1 && i2 < g2 && i12 < g12 {
                s1[i1] += v;
                s2[i2] += v;
                s12[i12] += v;
            }
        }

        if col_max_abs == 0.0 {
            return Ok((
                0.0,
                TwoWayReductionMeta {
                    raw_var: 0.0,
                    was_clipped: false,
                },
            ));
        }
        if col_max_abs > 1e-120 && col_max_abs < 1e120 && col_abs_sum.is_finite() {
            let mut s_max = 0.0_f64;
            let mut all_finite = true;
            for &v in s1.iter().chain(s2.iter()).chain(s12.iter()) {
                if !v.is_finite() {
                    all_finite = false;
                    break;
                }
                let av = v.abs();
                if av > s_max {
                    s_max = av;
                }
            }
            if all_finite
                && s_max > 1e-120
                && s_max < 1e120
                && col_max_abs <= 1e4 * s_max
                && col_abs_sum * 16.0 * f64::EPSILON <= 1e-11 * s_max
            {
                let v1 = dot4_self(s1);
                let v2 = dot4_self(s2);
                let v12 = dot4_self(s12);
                let raw_var = (v1 + v2) - v12;
                let err_est =
                    ((g1 as f64).sqrt() * v1 + (g2 as f64).sqrt() * v2 + (g12 as f64).sqrt() * v12)
                        * 8.0
                        * f64::EPSILON;
                if raw_var.is_finite() && raw_var > 0.0 && err_est <= 1e-12 * raw_var {
                    let se = raw_var.sqrt();
                    if se.is_finite() && se > 0.0 {
                        return Ok((
                            se,
                            TwoWayReductionMeta {
                                raw_var,
                                was_clipped: false,
                            },
                        ));
                    }
                }
            }
        }
    }

    if scratch.comp.len() < max_g {
        scratch.comp.resize(max_g, so_linalg::NeumaierSum::new());
    }

    group_sum_slice_coded_into(
        contrib,
        &c1.codes,
        &mut scratch.sums,
        &mut scratch.comp[..g1],
    )?;
    group_sum_slice_coded_into(
        contrib,
        &c2.codes,
        &mut scratch.sums2,
        &mut scratch.comp[..g2],
    )?;
    group_sum_slice_coded_into(
        contrib,
        &c12.codes,
        &mut scratch.sums12,
        &mut scratch.comp[..g12],
    )?;

    let mut max_abs = 0.0_f64;
    for &v in scratch
        .sums
        .iter()
        .chain(scratch.sums2.iter())
        .chain(scratch.sums12.iter())
    {
        if !v.is_finite() {
            return Err(SoError::NumericalInstability(
                "TwoWayCluster cluster sum overflowed to non-finite value".to_owned(),
            ));
        }
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        return Ok((
            0.0,
            TwoWayReductionMeta {
                raw_var: 0.0,
                was_clipped: false,
            },
        ));
    }

    let e0 = pow2_exponent(exact_pow2_scale(max_abs));
    let n_terms = 2usize.checked_mul(g1 + g2 + g12).ok_or_else(|| {
        SoError::NumericalInstability("TwoWayCluster term count overflow".to_owned())
    })?;
    scratch.cgm_terms.clear();
    if scratch.cgm_terms.capacity() < n_terms {
        scratch.cgm_terms.reserve(n_terms - scratch.cgm_terms.len());
    }

    for &v in &scratch.sums {
        if v != 0.0 {
            let u = scale_by_pow2_exp(v, -e0);
            let (hi, lo) = two_prod(u, u);
            scratch.cgm_terms.push(hi);
            scratch.cgm_terms.push(lo);
        }
    }
    for &v in &scratch.sums2 {
        if v != 0.0 {
            let u = scale_by_pow2_exp(v, -e0);
            let (hi, lo) = two_prod(u, u);
            scratch.cgm_terms.push(hi);
            scratch.cgm_terms.push(lo);
        }
    }
    for &v in &scratch.sums12 {
        if v != 0.0 {
            let u = scale_by_pow2_exp(v, -e0);
            let (hi, lo) = two_prod(u, u);
            scratch.cgm_terms.push(-hi);
            scratch.cgm_terms.push(-lo);
        }
    }

    let v_tilde = neumaier_sum(&scratch.cgm_terms)?;
    if !v_tilde.is_finite() {
        return Err(SoError::NumericalInstability(
            "TwoWayCluster CGM variance sum overflowed to non-finite value".to_owned(),
        ));
    }
    if v_tilde == 0.0 {
        return Ok((
            0.0,
            TwoWayReductionMeta {
                raw_var: 0.0,
                was_clipped: false,
            },
        ));
    }

    let raw_var = scale_by_pow2_exp(v_tilde, e0.saturating_mul(2));
    if v_tilde < 0.0 {
        return match policy {
            TwoWayPsdPolicy::ClipZero => Ok((
                0.0,
                TwoWayReductionMeta {
                    raw_var,
                    was_clipped: true,
                },
            )),
            TwoWayPsdPolicy::RawUnclipped | TwoWayPsdPolicy::StrictReject => {
                Err(SoError::NumericalInstability(format!(
                    "TwoWayCluster raw CGM variance was negative ({raw_var:.6e}) under {policy:?}"
                )))
            }
        };
    }

    let se = scale_by_pow2_exp(v_tilde.sqrt(), e0);
    if !se.is_finite() || se == 0.0 {
        return Err(SoError::NumericalInstability(
            "TwoWayCluster standard error overflowed or underflowed to non-finite/zero value"
                .to_owned(),
        ));
    }
    Ok((
        se,
        TwoWayReductionMeta {
            raw_var,
            was_clipped: false,
        },
    ))
}

/// Compute the raw HC0, one-way CR0, two-way CGM cluster, HAC, or Driscoll–Kraay standard error
/// of `inner` along with optional resolved HAC and two-way cluster metadata using reusable scratch.
///
/// Assumes [`validate_design_inner`] has already been checked for `inner` (or its parent
/// expression containing all leaves of `inner`).
pub(crate) fn reduce_se_with_meta_and_policy(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    psd_policy: TwoWayPsdPolicy,
    scratch: &mut ClusterScratch,
) -> SoResult<(f64, Option<HacReductionMeta>, Option<TwoWayReductionMeta>)> {
    match vcov {
        InferenceVcov::Hc0 => Ok((scaled_se_checked(inner.contributions())?, None, None)),
        InferenceVcov::Cr0 => {
            let Some(clusters) = inner.sample().clusters() else {
                return Err(SoError::InvalidInput(
                    "CR0 variance requires cluster labels on the root Sample".to_owned(),
                ));
            };
            let g = clusters.n_clusters;
            if scratch.sums.len() != g {
                scratch.sums.resize(g, 0.0);
            }
            if scratch.comp.len() < g {
                scratch.comp.resize(g, so_linalg::NeumaierSum::new());
            }
            group_sum_slice_coded_into(
                inner.contributions(),
                &clusters.codes,
                &mut scratch.sums,
                &mut scratch.comp[..g],
            )?;
            Ok((scaled_se_checked(&scratch.sums)?, None, None))
        }
        InferenceVcov::TwoWayCluster => {
            let (se, meta) = reduce_two_way_cluster_1d(
                inner.contributions(),
                inner.sample(),
                psd_policy,
                scratch,
            )?;
            Ok((se, None, Some(meta)))
        }
        InferenceVcov::Hac(spec) => {
            let (se, meta) = reduce_hac_se_with_meta(inner, spec, false, scratch)?;
            Ok((se, Some(meta), None))
        }
        InferenceVcov::DriscollKraay(spec) => {
            let (se, meta) = reduce_hac_se_with_meta(inner, spec, true, scratch)?;
            Ok((se, Some(meta), None))
        }
    }
}

/// Compute the raw HC0, CR0, TwoWayCluster, HAC, or Driscoll–Kraay standard error of `inner`.
pub(crate) fn reduce_se_inner_with_policy(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    psd_policy: TwoWayPsdPolicy,
    scratch: &mut ClusterScratch,
) -> SoResult<f64> {
    reduce_se_with_meta_and_policy(inner, vcov, psd_policy, scratch).map(|(se, _, _)| se)
}

#[cfg(test)]
pub(crate) fn reduce_se_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    scratch: &mut ClusterScratch,
) -> SoResult<f64> {
    reduce_se_inner_with_policy(inner, vcov, TwoWayPsdPolicy::ClipZero, scratch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::Estimate;
    use crate::sample::Sample;

    const TOL: f64 = 1e-12;

    const IDS: [i64; 8] = [41, 9, 70, 18, 23, 88, 4, 55];
    const SITE: [i64; 8] = [8, 8, 2, 2, 7, 7, 3, 3];
    const CA: [f64; 8] = [0.75, -1.0, -0.25, 0.0, 0.25, 0.25, -0.75, 0.75];
    const CB: [f64; 8] = [1.25, -1.5, -0.75, -0.25, 0.25, 1.0, -0.75, 0.75];
    const CTRL_IDS_REV: [i64; 4] = [4, 23, 70, 41];
    const CM_REV: [f64; 4] = [0.0, 0.0, 0.5, -0.5];
    const TRT_IDS: [i64; 4] = [9, 18, 88, 55];
    const CM_TRT: [f64; 4] = [-0.5, -0.25, 0.75, 0.0];

    fn raw_se(est: &Estimate, vcov: InferenceVcov) -> SoResult<f64> {
        let _ = validate_design_inner(&est.inner, vcov)?;
        let mut scratch = ClusterScratch::default();
        reduce_se_inner(&est.inner, vcov, &mut scratch)
    }

    fn checked_var_from_se(se: f64) -> SoResult<f64> {
        let var = se * se;
        if !var.is_finite() {
            return Err(SoError::NumericalInstability(
                "variance overflowed to non-finite value".to_owned(),
            ));
        }
        if se > 0.0 && var == 0.0 {
            return Err(SoError::NumericalInstability(
                "variance underflowed to zero despite positive standard error".to_owned(),
            ));
        }
        Ok(var)
    }

    fn raw_hc0_var(est: &Estimate) -> SoResult<f64> {
        checked_var_from_se(raw_se(est, InferenceVcov::Hc0)?)
    }

    fn raw_cr0_var(est: &Estimate) -> SoResult<f64> {
        checked_var_from_se(raw_se(est, InferenceVcov::Cr0)?)
    }

    fn assert_close(actual: f64, expected: f64, name: &str) {
        assert!(
            (actual - expected).abs() <= TOL,
            "{name}: actual={actual:.17e}, expected={expected:.17e}, diff={:.3e}",
            (actual - expected).abs()
        );
    }

    #[test]
    fn shared_sample_difference() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let all_rows = sample.rows();
        let ctrl_rows_rev = sample.select(&CTRL_IDS_REV).unwrap();
        let trt_rows = sample.select(&TRT_IDS).unwrap();

        let a = Estimate::from_contributions(&all_rows, 2.0, &CA, "ols:y7~t:t").unwrap();
        let b = Estimate::from_contributions(&all_rows, 4.0, &CB, "ols:y30~t:t").unwrap();
        let m =
            Estimate::from_contributions(&ctrl_rows_rev, 4.0, &CM_REV, "mean:late|ctrl").unwrap();
        let m_trt = Estimate::from_contributions(&trt_rows, 6.0, &CM_TRT, "mean:late|trt").unwrap();

        assert_eq!(m.support_len(), 4);
        for idx in [0, 2, 4, 6] {
            assert!(m.support().contains(idx));
        }
        for idx in [1, 3, 5, 7] {
            assert!(!m.support().contains(idx));
        }
        assert_eq!(
            m.contributions(),
            &[-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
        );

        let diff = b.try_sub(&a).unwrap();
        assert_close(diff.value(), 2.0, "b - a value");
        assert_eq!(
            diff.contributions(),
            &[0.5, -0.5, -0.5, -0.25, 0.0, 0.75, 0.0, 0.0]
        );

        let var_hc0_diff = raw_hc0_var(&diff).unwrap();
        let var_cr0_diff = raw_cr0_var(&diff).unwrap();
        assert_close(var_hc0_diff, 11.0 / 8.0, "HC0 Var(b - a)");
        assert_close(var_cr0_diff, 9.0 / 8.0, "CR0 Var(b - a)");

        let var_hc0_a = raw_hc0_var(&a).unwrap();
        let var_hc0_b = raw_hc0_var(&b).unwrap();
        let var_hc0_m = raw_hc0_var(&m).unwrap();
        assert_close(var_hc0_a, 46.0 / 16.0, "HC0 Var(a)");
        assert_close(var_hc0_b, 106.0 / 16.0, "HC0 Var(b)");
        assert_close(var_hc0_m, 8.0 / 16.0, "HC0 Var(m)");
        let naive_indep_hc0 = var_hc0_a + var_hc0_b;
        assert_close(naive_indep_hc0, 19.0 / 2.0, "naive marginal sum");
        assert!((var_hc0_diff - naive_indep_hc0).abs() > 8.0);

        let cov_hc0_ab = 0.5 * (var_hc0_a + var_hc0_b - var_hc0_diff);
        let cov_hc0_am =
            0.5 * (var_hc0_a + var_hc0_m - raw_hc0_var(&a.try_sub(&m).unwrap()).unwrap());
        let cov_hc0_bm =
            0.5 * (var_hc0_b + var_hc0_m - raw_hc0_var(&b.try_sub(&m).unwrap()).unwrap());
        assert_close(cov_hc0_ab, 65.0 / 16.0, "HC0 Cov(a, b)");
        assert_close(cov_hc0_am, -8.0 / 16.0, "HC0 Cov(a, m)");
        assert_close(cov_hc0_bm, -16.0 / 16.0, "HC0 Cov(b, m)");

        let var_cr0_a = raw_cr0_var(&a).unwrap();
        let var_cr0_b = raw_cr0_var(&b).unwrap();
        let var_cr0_m = raw_cr0_var(&m).unwrap();
        assert_close(var_cr0_a, 6.0 / 16.0, "CR0 Var(a)");
        assert_close(var_cr0_b, 42.0 / 16.0, "CR0 Var(b)");
        assert_close(var_cr0_m, 8.0 / 16.0, "CR0 Var(m)");
        let cov_cr0_ab = 0.5 * (var_cr0_a + var_cr0_b - var_cr0_diff);
        let cov_cr0_am =
            0.5 * (var_cr0_a + var_cr0_m - raw_cr0_var(&a.try_sub(&m).unwrap()).unwrap());
        let cov_cr0_bm =
            0.5 * (var_cr0_b + var_cr0_m - raw_cr0_var(&b.try_sub(&m).unwrap()).unwrap());
        assert_close(cov_cr0_ab, 15.0 / 16.0, "CR0 Cov(a, b)");
        assert_close(cov_cr0_am, 0.0, "CR0 Cov(a, m)");
        assert_close(cov_cr0_bm, -6.0 / 16.0, "CR0 Cov(b, m)");

        let late_diff = m_trt.try_sub(&m).unwrap();
        let cov_hc0_disjoint =
            0.5 * (raw_hc0_var(&m_trt).unwrap() + var_hc0_m - raw_hc0_var(&late_diff).unwrap());
        let cov_cr0_disjoint =
            0.5 * (raw_cr0_var(&m_trt).unwrap() + var_cr0_m - raw_cr0_var(&late_diff).unwrap());
        assert_close(cov_hc0_disjoint, 0.0, "HC0 Cov(disjoint means)");
        assert_close(cov_cr0_disjoint, 1.0 / 8.0, "CR0 Cov(disjoint means)");
        assert_close(
            raw_hc0_var(&late_diff).unwrap(),
            11.0 / 8.0,
            "HC0 Var(m_trt - m)",
        );
        assert_close(
            raw_cr0_var(&late_diff).unwrap(),
            9.0 / 8.0,
            "CR0 Var(m_trt - m)",
        );
    }

    #[test]
    fn partial_overlap_permuted() {
        let sample = Sample::new(&IDS, Some(&SITE)).unwrap();
        let u_ids = [41, 9, 70, 18, 23, 88];
        let u_signed = [2.0 / 3.0, -1.0, -2.0 / 3.0, 1.0 / 3.0, 0.0, 2.0 / 3.0];

        let v_ids_shuffled = [88, 55, 70, 4, 18, 23];
        let v_signed_shuffled = [
            1335.0 / 1444.0,
            -27.0 / 1444.0,
            -4.0 / 9.0,
            1640.0 / 3249.0,
            -341.0 / 361.0,
            -70.0 / 3249.0,
        ];
        let v_ids_root = [70, 18, 23, 88, 4, 55];
        let v_signed_root = [
            -4.0 / 9.0,
            -341.0 / 361.0,
            -70.0 / 3249.0,
            1335.0 / 1444.0,
            1640.0 / 3249.0,
            -27.0 / 1444.0,
        ];

        let u =
            Estimate::from_contributions(&sample.select(&u_ids).unwrap(), 2.0, &u_signed, "u:y7~t")
                .unwrap();
        let v_shuf = Estimate::from_contributions(
            &sample.select(&v_ids_shuffled).unwrap(),
            221.0 / 114.0,
            &v_signed_shuffled,
            "v:y30~t+y7",
        )
        .unwrap();
        let v_root = Estimate::from_contributions(
            &sample.select(&v_ids_root).unwrap(),
            221.0 / 114.0,
            &v_signed_root,
            "v:y30~t+y7",
        )
        .unwrap();

        assert_eq!(v_shuf.contributions(), v_root.contributions());
        assert_eq!(
            raw_se(&v_shuf, InferenceVcov::Hc0).unwrap().to_bits(),
            raw_se(&v_root, InferenceVcov::Hc0).unwrap().to_bits()
        );
        assert_eq!(
            raw_se(&v_shuf, InferenceVcov::Cr0).unwrap().to_bits(),
            raw_se(&v_root, InferenceVcov::Cr0).unwrap().to_bits()
        );

        let diff = v_shuf.try_sub(&u).unwrap();
        assert_close(diff.value(), 221.0 / 114.0 - 2.0, "v - u value");

        let var_hc0_u = raw_hc0_var(&u).unwrap();
        let var_hc0_v = raw_hc0_var(&v_shuf).unwrap();
        let var_hc0_diff = raw_hc0_var(&diff).unwrap();
        let cov_hc0_uv = 0.5 * (var_hc0_u + var_hc0_v - var_hc0_diff);
        assert_close(var_hc0_u, 22.0 / 9.0, "HC0 Var(u)");
        assert_close(var_hc0_v, 61_932_271.0 / 28_149_336.0, "HC0 Var(v)");
        assert_close(cov_hc0_uv, 11_653.0 / 19_494.0, "HC0 Cov(u, v)");
        assert_close(var_hc0_diff, 97_087_895.0 / 28_149_336.0, "HC0 Var(v - u)");

        let var_cr0_u = raw_cr0_var(&u).unwrap();
        let var_cr0_v = raw_cr0_var(&v_shuf).unwrap();
        let var_cr0_diff = raw_cr0_var(&diff).unwrap();
        let cov_cr0_uv = 0.5 * (var_cr0_u + var_cr0_v - var_cr0_diff);
        assert_close(var_cr0_u, 2.0 / 3.0, "CR0 Var(u)");
        assert_close(var_cr0_v, 83_914_903.0 / 28_149_336.0, "CR0 Var(v)");
        assert_close(cov_cr0_uv, 20_761.0 / 19_494.0, "CR0 Cov(u, v)");
        assert_close(var_cr0_diff, 42_723_359.0 / 28_149_336.0, "CR0 Var(v - u)");
    }

    #[test]
    fn severe_multi_tier_cancellation_cr0_preserves_exact_se() {
        // Review P1 counterexample: A = 2^120, B = 2^60, two clusters of 5 rows each.
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        let ids: [i64; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let clusters: [i64; 10] = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
        let sample = Sample::new(&ids, Some(&clusters)).unwrap();

        for (unit, expected_se) in [
            (1.0_f64, 2.0_f64.sqrt()),
            (129.0_f64, 129.0 * 2.0_f64.sqrt()),
        ] {
            let buried = [a, b, unit, -b, -a, -a, -b, -unit, b, a];
            let trailing = [a, b, -b, -a, unit, -a, -b, b, a, -unit];

            for contrib in [buried, trailing] {
                let est =
                    Estimate::from_contributions(&sample.rows(), 5.0, &contrib, "cancel_test")
                        .unwrap();
                let se = raw_se(&est, InferenceVcov::Cr0).unwrap();
                assert!(
                    (se - expected_se).abs() < 1e-14 * expected_se.max(1.0),
                    "unit={unit}: se={se:.17e}, expected={expected_se:.17e}"
                );
                assert_eq!(est.leaves().next().unwrap().centering_residual, 0.0);
            }
        }

        // True exact cancellation still gives exact 0.0.
        let true_zero = [a, b, -b, -a, 0.0, -a, -b, b, a, 0.0];
        let est_z =
            Estimate::from_contributions(&sample.rows(), 0.0, &true_zero, "true_zero").unwrap();
        assert_eq!(raw_se(&est_z, InferenceVcov::Cr0).unwrap(), 0.0);
    }

    #[test]
    fn numerical_stability_scaling_underflow_and_compensated_clusters() {
        let s = Sample::new(&[1, 2], None).unwrap();

        let huge = Estimate::from_contributions(&s.rows(), 1.0, &[1e200, -1e200], "huge").unwrap();
        let se_huge = raw_se(&huge, InferenceVcov::Hc0).unwrap();
        assert!((se_huge / (2.0_f64.sqrt() * 1e200) - 1.0).abs() < 1e-14);
        assert!(matches!(
            raw_hc0_var(&huge),
            Err(SoError::NumericalInstability(_))
        ));

        for scale in [1e-200_f64, 1e-320_f64] {
            let tiny =
                Estimate::from_contributions(&s.rows(), 0.0, &[scale, -scale], "tiny").unwrap();
            let se_tiny = raw_se(&tiny, InferenceVcov::Hc0).unwrap();
            assert!(se_tiny > 0.0);
            assert!((se_tiny / (2.0_f64.sqrt() * scale) - 1.0).abs() < 1e-3);
            assert!(matches!(
                raw_hc0_var(&tiny),
                Err(SoError::NumericalInstability(_))
            ));
        }

        // Overflowing centering sum rejected at construction.
        assert!(matches!(
            Estimate::from_contributions(&s.rows(), 0.0, &[1e308, 1e308], "overflow_sum"),
            Err(SoError::NumericalInstability(_))
        ));

        // Centered pair whose norm exceeds f64::MAX flags SE overflow.
        let ovf = Estimate::from_contributions(&s.rows(), 0.0, &[1.5e308, -1.5e308], "overflow_se")
            .unwrap();
        assert!(matches!(
            raw_se(&ovf, InferenceVcov::Hc0),
            Err(SoError::NumericalInstability(_))
        ));

        // Representable norm right at f64::MAX succeeds cleanly without spurious overflow.
        let bx = 1.447_252_578_929_594e308_f64;
        let by = 1.066_377_315_921_873_6e308_f64;
        let s_bnd = Sample::new(&[1, 2, 3, 4], None).unwrap();
        // Use 2-row centered-in-sign pair [bx, -by] whose sum is finite (bx - by > 0) and
        // whose L2 norm is exactly f64::MAX.
        let bnd_rows = s_bnd.select(&[1, 2]).unwrap();
        let bnd = Estimate::from_contributions(&bnd_rows, 0.0, &[bx, -by], "boundary_max").unwrap();
        assert_eq!(raw_se(&bnd, InferenceVcov::Hc0).unwrap(), f64::MAX);
    }
}
