//! Internal raw HC0, one-way CR0, composable 1D HAC, and panel Driscoll–Kraay
//! variance/SE reductions over signed contributions.

use std::f64::consts::PI;

use so_core::{HacKernel, SoError, SoResult};
use so_linalg::{accurate_mean, group_sum_slice_coded_into, l2_norm};
use so_special::NeumaierSum;

use crate::estimate::{Cr0RestrictionKind, EstimateInner};
use crate::infer::{HacBandwidth, HacSpec, InferenceVcov};

/// Reusable $O(G)$ / $O(T)$ scratch buffers for CR0, HAC, and Driscoll–Kraay reductions.
#[derive(Debug, Default)]
pub(crate) struct ClusterScratch {
    sums: Vec<f64>,
    comp: Vec<f64>,
    norm_buf: Vec<f64>,
}

/// Resolved HAC / Driscoll–Kraay metadata produced during reduction for audit explanations.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HacReductionMeta {
    pub(crate) time_periods: usize,
    pub(crate) resolved_bandwidth: f64,
    pub(crate) resolved_max_lag: usize,
}

/// Exact power-of-two scale $s = 2^k$ for any finite positive `v` (normal or subnormal)
/// so that `v / s` lies in `[1.0, 2.0)` with 0-ULP mantissa shift.
#[inline]
pub(crate) fn exact_pow2_scale(v: f64) -> f64 {
    debug_assert!(v.is_finite() && v > 0.0);
    if v >= f64::MIN_POSITIVE {
        f64::from_bits(v.to_bits() & 0x7ff0_0000_0000_0000)
    } else {
        let bits = v.to_bits();
        let highest_bit = 63 - bits.leading_zeros();
        f64::from_bits(1_u64 << highest_bit)
    }
}

/// Branchless Knuth `TwoSum` addition `(s, e)` with exact rounding error `a + b == s + e`.
#[inline(always)]
fn two_sum_step(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// 4-lane branchless Knuth `TwoSum` dot product: strictly as accurate as `NeumaierSum`
/// with zero data-dependent branches so LLVM auto-vectorizes the inner loop.
#[inline]
fn neumaier_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let (ca, ra) = a.as_chunks::<4>();
    let (cb, rb) = b.as_chunks::<4>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        let (ns0, e0) = two_sum_step(s0, xa[0] * xb[0]);
        s0 = ns0;
        c0 += e0;
        let (ns1, e1) = two_sum_step(s1, xa[1] * xb[1]);
        s1 = ns1;
        c1 += e1;
        let (ns2, e2) = two_sum_step(s2, xa[2] * xb[2]);
        s2 = ns2;
        c2 += e2;
        let (ns3, e3) = two_sum_step(s3, xa[3] * xb[3]);
        s3 = ns3;
        c3 += e3;
    }
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        let (ns0, e0) = two_sum_step(s0, x * y);
        s0 = ns0;
        c0 += e0;
    }

    let (s01, e01) = two_sum_step(s0, s1);
    let (s23, e23) = two_sum_step(s2, s3);
    let (stot, etot) = two_sum_step(s01, s23);
    stot + ((c0 + c1) + (c2 + c3) + e01 + e23 + etot)
}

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

    let sig0 = neumaier_dot(c_norm, c_norm) / tf;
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
        let sig_j = neumaier_dot(&c_norm[lag..], &c_norm[..t_len - lag]) / tf;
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
fn floor_cap_lag(bw: f64, max_possible: usize) -> usize {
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

fn validate_hac_design(
    inner: &EstimateInner,
    spec: HacSpec,
    driscoll_kraay: bool,
) -> SoResult<usize> {
    let mode_name = if driscoll_kraay {
        "DriscollKraay"
    } else {
        "HAC"
    };
    let Some(ta) = inner.sample().time_axis_index() else {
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

/// Validate that `inner` has at least one statistical leaf and satisfies all design
/// requirements for `vcov`. Returns the number of active clusters on the union support
/// when root cluster labels exist.
pub(crate) fn validate_design_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
) -> SoResult<Option<usize>> {
    if inner.leaves().is_empty() {
        return Err(SoError::InvalidInput(
            "inference requires an estimate with at least one statistical leaf".to_owned(),
        ));
    }

    let union_clusters = inner.active_clusters();
    match vcov {
        InferenceVcov::Hc0 => {}
        InferenceVcov::Cr0 => {
            if inner.sample().clusters().is_none() {
                return Err(SoError::InvalidInput(
                    "CR0 variance requires cluster labels on the root Sample".to_owned(),
                ));
            }

            let mut first_uncertainty: Option<(&str, &str)> = None;
            for leaf_record in inner.leaves() {
                let leaf = leaf_record.info();
                if let Some(ref restriction) = leaf.cr0_restriction {
                    match restriction.kind {
                        Cr0RestrictionKind::InsufficientIndependentClusters {
                            effective_clusters,
                        } => {
                            return Err(SoError::InsufficientObservations {
                                context: format!(
                                    "CR0 rejected for participating leaf `{}`: {}",
                                    leaf.label, restriction.reason
                                ),
                                required: 2,
                                actual: effective_clusters,
                            });
                        }
                        Cr0RestrictionKind::NumericalUncertainty => {
                            if first_uncertainty.is_none() {
                                first_uncertainty =
                                    Some((leaf.label.as_str(), restriction.reason.as_str()));
                            }
                        }
                    }
                }
                let leaf_clusters = leaf.active_clusters.unwrap_or(0);
                if leaf_clusters < 2 {
                    return Err(SoError::InsufficientObservations {
                        context: format!(
                            "CR0 requires at least 2 active clusters for participating leaf `{}`",
                            leaf.label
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
        InferenceVcov::Hac(spec) => {
            let _ = validate_hac_design(inner, spec, false)?;
        }
        InferenceVcov::DriscollKraay(spec) => {
            let _ = validate_hac_design(inner, spec, true)?;
        }
    }

    Ok(union_clusters)
}

/// Shared 1D HAC variance/SE reduction over a regularly-spaced contribution slice `series`
/// using caller-provided scratch `norm_buf` (same length as `series`), enabling zero-heap
/// stack fast paths in [`crate::hac_mean_test`] while sharing 100% of kernel/bandwidth math
/// with [`crate::Estimate::infer`].
pub(crate) fn reduce_hac_1d_slice(
    series: &[f64],
    spec: HacSpec,
    norm_buf: &mut [f64],
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = series.len();
    if norm_buf.len() != t_periods {
        return Err(SoError::DimensionMismatch {
            context: "reduce_hac_1d_slice norm_buf".to_owned(),
            expected: t_periods,
            actual: norm_buf.len(),
        });
    }

    let mut max_abs = 0.0_f64;
    for &v in series {
        if !v.is_finite() {
            return Err(SoError::NumericalInstability(
                "HAC calendar contribution series contains non-finite value".to_owned(),
            ));
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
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
    reduce_hac_1d_normalized(norm_buf, scale, spec)
}

/// Core 1D HAC standard-error reduction on an already-equilibrated slice `norm_buf`
/// representing `series[t] = scale * norm_buf[t]` with `scale > 0`.
pub(crate) fn reduce_hac_1d_normalized(
    norm_buf: &[f64],
    scale: f64,
    spec: HacSpec,
) -> SoResult<(f64, HacReductionMeta)> {
    let t_periods = norm_buf.len();
    let (bw, max_lag) = match spec.bandwidth {
        HacBandwidth::FixedLags(0) => (0.0, 0),
        HacBandwidth::FixedLags(lags) => match spec.kernel {
            HacKernel::Bartlett | HacKernel::Parzen => ((lags + 1) as f64, lags),
            HacKernel::QuadraticSpectral => (lags as f64, t_periods - 1),
        },
        HacBandwidth::FixedBandwidth(bw) => {
            let max_lag = match spec.kernel {
                HacKernel::QuadraticSpectral => t_periods - 1,
                HacKernel::Bartlett | HacKernel::Parzen => floor_cap_lag(bw, t_periods - 1),
            };
            (bw, max_lag)
        }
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
    };

    if max_lag == 0 || bw <= 0.0 {
        let v_norm = neumaier_dot(norm_buf, norm_buf);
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
    v_acc.add(neumaier_dot(norm_buf, norm_buf));
    for lag in 1..=max_lag {
        let w = hac_kernel_weight(spec.kernel, (lag as f64) / bw);
        if w == 0.0 {
            continue;
        }
        let gamma_l = neumaier_dot(&norm_buf[lag..], &norm_buf[..t_periods - lag]);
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
    if scratch.sums.len() != t_periods {
        scratch.sums.resize(t_periods, 0.0);
    }
    if driscoll_kraay && ta.has_duplicates {
        if scratch.comp.len() != t_periods {
            scratch.comp.resize(t_periods, 0.0);
        }
        group_sum_slice_coded_into(
            contrib,
            &ta.period_codes,
            &mut scratch.sums,
            &mut scratch.comp,
        )?;
    } else {
        for (t, &root_idx) in ta.sorted_root_order.iter().enumerate() {
            scratch.sums[t] = contrib[root_idx];
        }
    }

    if scratch.norm_buf.len() != t_periods {
        scratch.norm_buf.resize(t_periods, 0.0);
    }
    reduce_hac_1d_slice(&scratch.sums, spec, &mut scratch.norm_buf)
}

/// Compute the raw HC0, one-way CR0, HAC, or Driscoll–Kraay standard error of `inner`
/// along with optional resolved HAC metadata using reusable scratch.
///
/// Assumes [`validate_design_inner`] has already been checked for `inner` (or its parent
/// expression containing all leaves of `inner`).
pub(crate) fn reduce_se_with_meta(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    scratch: &mut ClusterScratch,
) -> SoResult<(f64, Option<HacReductionMeta>)> {
    match vcov {
        InferenceVcov::Hc0 => Ok((scaled_se_checked(inner.contributions())?, None)),
        InferenceVcov::Cr0 => {
            let Some(clusters) = inner.sample().clusters() else {
                return Err(SoError::InvalidInput(
                    "CR0 variance requires cluster labels on the root Sample".to_owned(),
                ));
            };
            let g = clusters.n_clusters;
            if scratch.sums.len() != g {
                scratch.sums.resize(g, 0.0);
                scratch.comp.resize(g, 0.0);
            }
            group_sum_slice_coded_into(
                inner.contributions(),
                &clusters.codes,
                &mut scratch.sums,
                &mut scratch.comp,
            )?;
            Ok((scaled_se_checked(&scratch.sums)?, None))
        }
        InferenceVcov::Hac(spec) => {
            let (se, meta) = reduce_hac_se_with_meta(inner, spec, false, scratch)?;
            Ok((se, Some(meta)))
        }
        InferenceVcov::DriscollKraay(spec) => {
            let (se, meta) = reduce_hac_se_with_meta(inner, spec, true, scratch)?;
            Ok((se, Some(meta)))
        }
    }
}

/// Compute the raw HC0, CR0, HAC, or Driscoll–Kraay standard error of `inner`.
pub(crate) fn reduce_se_inner(
    inner: &EstimateInner,
    vcov: InferenceVcov,
    scratch: &mut ClusterScratch,
) -> SoResult<f64> {
    reduce_se_with_meta(inner, vcov, scratch).map(|(se, _)| se)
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
