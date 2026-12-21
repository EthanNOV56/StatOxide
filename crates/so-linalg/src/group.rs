//! Deterministic one-way group aggregation and accurate compensated/exact summation primitives.
//!
//! Shared by cluster-robust / Driscoll–Kraay covariance aggregation in `so-reg`
//! and unit/cluster influence-function reductions in `so-infer`.
//!
//! # Numerical Accuracy
//!
//! Summation runs a fast single-pass Neumaier compensated loop while tracking the
//! absolute magnitude sum $\sum |x_i|$ and element count per group. Whenever a group
//! exhibits high cancellation risk (including any nonzero input summing to zero,
//! near-cancellation where Neumaier's second-order error bound is no longer negligible,
//! or intermediate overflow), that group is re-evaluated with an internal `ExactAccumulator`: a
//! 2176-bit fixed-point exact integer superaccumulator (34 `u64` words each for positive
//! and negative sums, exact in units of $2^{-1074}$) followed by a single correctly rounded
//! IEEE-754 round-to-nearest-even conversion. This eliminates all cross-bucket cancellation
//! artifacts across the entire finite `f64` domain while keeping $O(N + G)$ fast-path speed
//! on well-conditioned data.

pub use linearspan::two_sum;
use linearspan::{ExactAccumulator, NeumaierSum};
use std::collections::BTreeMap;

use linearspan::{Mat, MatRef};
use so_core::{SoError, SoResult};

/// Exact powers of 2 used to keep `two_sum` free of overflow and subnormal low-bit loss.
const MEAN_HUGE_SCALE_DOWN: f64 = f64::from_bits(((1023 - 64) as u64) << 52); // 2^-64
const MEAN_HUGE_SCALE_UP: f64 = f64::from_bits(((1023 + 64) as u64) << 52); // 2^64
const MEAN_TINY_SCALE_UP: f64 = f64::from_bits(((1023 + 500) as u64) << 52); // 2^500
const MEAN_TINY_SCALE_DOWN: f64 = f64::from_bits(((1023 - 500) as u64) << 52); // 2^-500
const MEAN_TINY_THRESHOLD: f64 = f64::from_bits(((1023 - 900) as u64) << 52); // 2^-900

/// Add two normalized double-double scalars `(a_hi + a_lo) + (b_hi + b_lo)`, returning
/// `((res_hi, res_lo), step_err_bound)` where `step_err_bound` bounds any 3rd-order tail
/// discarded beyond two `f64` limbs.
///
/// # Errors
///
/// Returns [`SoError::NumericalInstability`] if the sum overflows to a non-finite value.
pub fn dd_add_with_err(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> SoResult<((f64, f64), f64)> {
    linearspan::dd_add_with_err(a_hi, a_lo, b_hi, b_lo).map_err(crate::map_error)
}

/// Deterministically sum a finite slice with a fast Neumaier pass and an exact 2176-bit
/// fixed-point superaccumulator fallback under cancellation risk.
///
/// # Errors
///
/// Returns [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if the exact sum overflows `f64::MAX`.
pub fn neumaier_sum(values: &[f64]) -> SoResult<f64> {
    linearspan::neumaier_sum(values).map_err(crate::map_error)
}

/// Two-part sample mean `(mean + mean_lo)` with scalar rounding bound and signed unit
/// contributions $c_i = (y_i - \bar y) / m$.
#[derive(Debug, Clone)]
pub struct MeanEstimateParts {
    /// Primary `f64` point estimate.
    pub mean: f64,
    /// Signed low-order residual such that `mean + mean_lo` preserves two-part accuracy.
    pub mean_lo: f64,
    /// Upper bound on residual scalar error beyond `(mean, mean_lo)`.
    pub err_bound: f64,
    /// Signed unit contributions $(y_i - \bar y) / m$.
    pub contributions: Vec<f64>,
}

/// Two-part sample mean `(mean + mean_lo)` with scalar rounding bound and centered residuals
/// $y_i - \bar y$.
#[derive(Debug, Clone)]
pub struct MeanResidualsParts {
    /// Primary `f64` point estimate.
    pub mean: f64,
    /// Signed low-order residual such that `mean + mean_lo` preserves two-part accuracy.
    pub mean_lo: f64,
    /// Upper bound on residual scalar error beyond `(mean, mean_lo)`.
    pub err_bound: f64,
    /// Centered residuals $y_i - \bar y$.
    pub residuals: Vec<f64>,
}

/// Output mode for [`accurate_mean_core`].
#[derive(Clone, Copy)]
enum MeanOutputMode {
    MeanOnly,
    Residuals,
    Contributions,
}

/// Internal return bundle from [`accurate_mean_core`] and [`accurate_mean_dispatch`].
struct MeanCoreOutput {
    mean: f64,
    mean_lo: f64,
    err_bound: f64,
    values: Vec<f64>,
}

/// Internal two-part mean computation using Knuth's [`two_sum`] residual splitting and
/// [`ExactAccumulator`] fallback on high-cancellation or overflow inputs.
///
/// Returns `Ok(None)` when unscaled intermediates overflow `f64::MAX` so the caller can retry
/// with an exact power-of-2 downscale.
fn accurate_mean_core(
    xs: &[f64],
    scale_back: f64,
    mode: MeanOutputMode,
) -> SoResult<Option<MeanCoreOutput>> {
    let m = xs.len();
    let mf = m as f64;
    let Ok(total) = neumaier_sum(xs) else {
        return Ok(None);
    };
    let m0 = total / mf;
    if !m0.is_finite() {
        return Ok(None);
    }

    // Error-free TwoSum residual split: x_i - m0 = hi_i + lo_i with zero dropped low bits.
    let mut sum = NeumaierSum::new();
    for &x in xs {
        let (hi, lo) = two_sum(x, -m0);
        if !hi.is_finite() || !lo.is_finite() {
            return Ok(None);
        }
        sum.add(hi).map_err(crate::map_error)?;
        sum.add(lo).map_err(crate::map_error)?;
    }
    let corr_sum = if let Some(corr_total) = sum.finish() {
        corr_total
    } else {
        let mut exact = ExactAccumulator::default();
        for &x in xs {
            let (hi, lo) = two_sum(x, -m0);
            exact.add(hi);
            exact.add(lo);
        }
        let Some(exact_corr) = exact.finalize_checked() else {
            return Ok(None);
        };
        exact_corr
    };

    let delta = corr_sum / mf;
    if !delta.is_finite() {
        return Ok(None);
    }
    let (mut mu_hi, mut mu_lo) = two_sum(m0, delta);
    if !mu_hi.is_finite() || !mu_lo.is_finite() {
        return Ok(None);
    }
    let raw_delta_err = 4.0 * f64::EPSILON * delta.abs();
    let mut err_bound = if delta != 0.0 && raw_delta_err == 0.0 {
        f64::from_bits(1) * scale_back
    } else {
        raw_delta_err * scale_back
    };
    if scale_back != 1.0 {
        let raw_lo = mu_lo;
        mu_hi *= scale_back;
        mu_lo *= scale_back;
        if raw_lo != 0.0 && mu_lo == 0.0 {
            err_bound += f64::from_bits(1);
        }
    }
    if !mu_hi.is_finite() || !mu_lo.is_finite() || !err_bound.is_finite() {
        return Err(SoError::NumericalInstability(
            "accurate_mean: sample mean is non-finite".to_owned(),
        ));
    }
    if mu_hi == 0.0 {
        mu_lo = 0.0;
    }

    let out_vec = match mode {
        MeanOutputMode::MeanOnly => Vec::new(),
        MeanOutputMode::Residuals => {
            let mut res = Vec::with_capacity(m);
            for (idx, &x) in xs.iter().enumerate() {
                let (hi, lo) = two_sum(x, -m0);
                let r_scaled = neumaier_sum(&[hi, lo, -delta])?;
                let r = if scale_back == 1.0 {
                    r_scaled
                } else {
                    r_scaled * scale_back
                };
                if !r.is_finite() || (r_scaled != 0.0 && r == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "accurate_mean_and_residuals: residual not representable at index {idx}"
                    )));
                }
                res.push(r);
            }
            res
        }
        MeanOutputMode::Contributions => {
            let mut signed = Vec::with_capacity(m);
            for (idx, &x) in xs.iter().enumerate() {
                let (hi, lo) = two_sum(x, -m0);
                let r_scaled = neumaier_sum(&[hi, lo, -delta])?;
                let c_scaled = r_scaled / mf;
                let c = if scale_back == 1.0 {
                    c_scaled
                } else {
                    c_scaled * scale_back
                };
                if !c.is_finite() || (r_scaled != 0.0 && c == 0.0) {
                    return Err(SoError::NumericalInstability(format!(
                        "mean_estimate: nonzero contribution not representable at local index {idx}"
                    )));
                }
                signed.push(c);
            }
            signed
        }
    };

    Ok(Some(MeanCoreOutput {
        mean: mu_hi,
        mean_lo: mu_lo,
        err_bound,
        values: out_vec,
    }))
}

/// Fast 4-lane branchless Ogita–Rump–Oishi `Sum2` mean and two-part residual evaluation for
/// finite, non-constant, ordinary-scale inputs (`max_abs < 1e140`, `span > 1e-140`).
///
/// Computes `m0 = plain_sum / m`, evaluates `sum_i (x_i - m0)` via 4-wide error-free `two_sum`
/// compensated lanes with an explicit certified error bound, and falls back (`Ok(None)`) to
/// [`accurate_mean_core`] (`ExactAccumulator`) whenever the certified residual error exceeds
/// `1/16 ULP` of `mu_hi`, `mu_hi == 0.0`, or any output entry overflows/underflows.
fn accurate_mean_fast(
    xs: &[f64],
    plain_sum: f64,
    max_abs: f64,
    span: f64,
    mode: MeanOutputMode,
) -> SoResult<Option<MeanCoreOutput>> {
    let m = xs.len();
    let mf = m as f64;
    let m0 = plain_sum / mf;
    if !m0.is_finite() {
        return Ok(None);
    }
    let neg_m0 = -m0;

    let (chunks, rem) = xs.as_chunks::<4>();
    let mut s = [0.0_f64; 4];
    let mut c = [0.0_f64; 4];
    let mut abs_hi = [0.0_f64; 4];
    let mut abs_lo = [0.0_f64; 4];
    for &[x0, x1, x2, x3] in chunks {
        let (h0, l0) = two_sum(x0, neg_m0);
        let (ns0, e0) = two_sum(s[0], h0);
        s[0] = ns0;
        c[0] += e0 + l0;
        abs_hi[0] += h0.abs();
        abs_lo[0] += l0.abs();

        let (h1, l1) = two_sum(x1, neg_m0);
        let (ns1, e1) = two_sum(s[1], h1);
        s[1] = ns1;
        c[1] += e1 + l1;
        abs_hi[1] += h1.abs();
        abs_lo[1] += l1.abs();

        let (h2, l2) = two_sum(x2, neg_m0);
        let (ns2, e2) = two_sum(s[2], h2);
        s[2] = ns2;
        c[2] += e2 + l2;
        abs_hi[2] += h2.abs();
        abs_lo[2] += l2.abs();

        let (h3, l3) = two_sum(x3, neg_m0);
        let (ns3, e3) = two_sum(s[3], h3);
        s[3] = ns3;
        c[3] += e3 + l3;
        abs_hi[3] += h3.abs();
        abs_lo[3] += l3.abs();
    }
    for (k, &x) in rem.iter().enumerate() {
        let (h, l) = two_sum(x, neg_m0);
        let (ns, e) = two_sum(s[k], h);
        s[k] = ns;
        c[k] += e + l;
        abs_hi[k] += h.abs();
        abs_lo[k] += l.abs();
    }

    let Ok(corr_sum) = neumaier_sum(&[s[0], s[1], s[2], s[3], c[0], c[1], c[2], c[3]]) else {
        return Ok(None);
    };
    let k_len = m.div_ceil(4) as f64;
    let g = (k_len + 2.0) * (0.5 * f64::EPSILON);
    if g >= 0.01 {
        return Ok(None);
    }
    let abs_hi_tot = (abs_hi[0] + abs_hi[1]) + (abs_hi[2] + abs_hi[3]);
    let abs_lo_tot = (abs_lo[0] + abs_lo[1]) + (abs_lo[2] + abs_lo[3]);
    let corr_err = (2.0 * g * g) * abs_hi_tot + (2.0 * g) * abs_lo_tot;
    let delta = corr_sum / mf;
    let delta_sum2_err = corr_err / mf;
    if !delta.is_finite() || !delta_sum2_err.is_finite() {
        return Ok(None);
    }

    let (mu_hi, mu_lo) = two_sum(m0, delta);
    if !mu_hi.is_finite() || !mu_lo.is_finite() || mu_hi == 0.0 {
        return Ok(None);
    }
    if delta_sum2_err > 0.0625 * f64::EPSILON * mu_hi.abs() {
        return Ok(None);
    }
    if delta.abs() > 4.0 * f64::EPSILON * max_abs + span / mf {
        return Ok(None);
    }

    let raw_delta_err = 4.0 * f64::EPSILON * delta.abs();
    let base_err = if delta != 0.0 && raw_delta_err == 0.0 {
        f64::from_bits(1)
    } else {
        raw_delta_err
    };
    let err_bound = base_err + delta_sum2_err;
    if !err_bound.is_finite() {
        return Ok(None);
    }

    let neg_delta = -delta;
    let out_vec = match mode {
        MeanOutputMode::MeanOnly => Vec::new(),
        MeanOutputMode::Residuals => {
            let mut res = vec![0.0_f64; m];
            let (dst_chunks, dst_rem) = res.as_chunks_mut::<4>();
            let (src_chunks, src_rem) = xs.as_chunks::<4>();
            let mut ok = true;
            for (d, &[x0, x1, x2, x3]) in dst_chunks.iter_mut().zip(src_chunks) {
                let (h0, l0) = two_sum(x0, neg_m0);
                let (a0, e0) = two_sum(h0, neg_delta);
                let (b0, f0) = two_sum(a0, l0);
                let r0 = b0 + (e0 + f0);

                let (h1, l1) = two_sum(x1, neg_m0);
                let (a1, e1) = two_sum(h1, neg_delta);
                let (b1, f1) = two_sum(a1, l1);
                let r1 = b1 + (e1 + f1);

                let (h2, l2) = two_sum(x2, neg_m0);
                let (a2, e2) = two_sum(h2, neg_delta);
                let (b2, f2) = two_sum(a2, l2);
                let r2 = b2 + (e2 + f2);

                let (h3, l3) = two_sum(x3, neg_m0);
                let (a3, e3) = two_sum(h3, neg_delta);
                let (b3, f3) = two_sum(a3, l3);
                let r3 = b3 + (e3 + f3);

                ok &= r0.is_finite() & r1.is_finite() & r2.is_finite() & r3.is_finite();
                *d = [r0, r1, r2, r3];
            }
            for (slot, &x) in dst_rem.iter_mut().zip(src_rem) {
                let (h, l) = two_sum(x, neg_m0);
                let (a, e) = two_sum(h, neg_delta);
                let (b, f) = two_sum(a, l);
                let r = b + (e + f);
                ok &= r.is_finite();
                *slot = r;
            }
            if !ok {
                return Ok(None);
            }
            res
        }
        MeanOutputMode::Contributions => {
            let mut signed = vec![0.0_f64; m];
            let (dst_chunks, dst_rem) = signed.as_chunks_mut::<4>();
            let (src_chunks, src_rem) = xs.as_chunks::<4>();
            let mut ok = true;
            for (d, &[x0, x1, x2, x3]) in dst_chunks.iter_mut().zip(src_chunks) {
                let (h0, l0) = two_sum(x0, neg_m0);
                let (a0, e0) = two_sum(h0, neg_delta);
                let (b0, f0) = two_sum(a0, l0);
                let r0 = b0 + (e0 + f0);
                let c0 = r0 / mf;

                let (h1, l1) = two_sum(x1, neg_m0);
                let (a1, e1) = two_sum(h1, neg_delta);
                let (b1, f1) = two_sum(a1, l1);
                let r1 = b1 + (e1 + f1);
                let c1 = r1 / mf;

                let (h2, l2) = two_sum(x2, neg_m0);
                let (a2, e2) = two_sum(h2, neg_delta);
                let (b2, f2) = two_sum(a2, l2);
                let r2 = b2 + (e2 + f2);
                let c2 = r2 / mf;

                let (h3, l3) = two_sum(x3, neg_m0);
                let (a3, e3) = two_sum(h3, neg_delta);
                let (b3, f3) = two_sum(a3, l3);
                let r3 = b3 + (e3 + f3);
                let c3 = r3 / mf;

                ok &= c0.is_finite()
                    & ((r0 == 0.0) | (c0 != 0.0))
                    & c1.is_finite()
                    & ((r1 == 0.0) | (c1 != 0.0))
                    & c2.is_finite()
                    & ((r2 == 0.0) | (c2 != 0.0))
                    & c3.is_finite()
                    & ((r3 == 0.0) | (c3 != 0.0));
                *d = [c0, c1, c2, c3];
            }
            for (slot, &x) in dst_rem.iter_mut().zip(src_rem) {
                let (h, l) = two_sum(x, neg_m0);
                let (a, e) = two_sum(h, neg_delta);
                let (b, f) = two_sum(a, l);
                let r = b + (e + f);
                let c = r / mf;
                ok &= c.is_finite() & ((r == 0.0) | (c != 0.0));
                *slot = c;
            }
            if !ok {
                return Ok(None);
            }
            signed
        }
    };

    Ok(Some(MeanCoreOutput {
        mean: mu_hi,
        mean_lo: mu_lo,
        err_bound,
        values: out_vec,
    }))
}

fn accurate_mean_dispatch(values: &[f64], mode: MeanOutputMode) -> SoResult<MeanCoreOutput> {
    let m = values.len();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "accurate_mean".to_owned(),
            required: 1,
            actual: 0,
        });
    }

    // Fused 4-wide scan computing sum, min, and max without per-element finiteness branches.
    // Any NaN or ±Inf forces `plain_sum` to be non-finite, triggering exact-index validation.
    let first = values[0];
    let (chunks, rem) = values.as_chunks::<4>();
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut min0 = first;
    let mut min1 = first;
    let mut min2 = first;
    let mut min3 = first;
    let mut max0 = first;
    let mut max1 = first;
    let mut max2 = first;
    let mut max3 = first;
    for &[v0, v1, v2, v3] in chunks {
        s0 += v0;
        s1 += v1;
        s2 += v2;
        s3 += v3;
        if v0 < min0 {
            min0 = v0;
        }
        if v0 > max0 {
            max0 = v0;
        }
        if v1 < min1 {
            min1 = v1;
        }
        if v1 > max1 {
            max1 = v1;
        }
        if v2 < min2 {
            min2 = v2;
        }
        if v2 > max2 {
            max2 = v2;
        }
        if v3 < min3 {
            min3 = v3;
        }
        if v3 > max3 {
            max3 = v3;
        }
    }
    let mut min_v = min0.min(min1).min(min2.min(min3));
    let mut max_v = max0.max(max1).max(max2.max(max3));
    let mut s_rem = 0.0_f64;
    for &v in rem {
        s_rem += v;
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let plain_sum = ((s0 + s1) + (s2 + s3)) + s_rem;
    if !plain_sum.is_finite() {
        let mut all_equal = true;
        for (index, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "values".to_owned(),
                    index,
                });
            }
            if v != first {
                all_equal = false;
            }
        }
        if all_equal {
            let out_vec = match mode {
                MeanOutputMode::MeanOnly => Vec::new(),
                MeanOutputMode::Residuals | MeanOutputMode::Contributions => vec![0.0_f64; m],
            };
            return Ok(MeanCoreOutput {
                mean: first,
                mean_lo: 0.0,
                err_bound: 0.0,
                values: out_vec,
            });
        }
        // All elements are finite, but their unscaled sum overflowed: go straight to scaled core.
        let scaled: Vec<f64> = values.iter().map(|&v| v * MEAN_HUGE_SCALE_DOWN).collect();
        return accurate_mean_core(&scaled, MEAN_HUGE_SCALE_UP, mode)?.ok_or_else(|| {
            SoError::NumericalInstability(
                "accurate_mean: unable to evaluate mean safely in f64".to_owned(),
            )
        });
    }

    if min_v == max_v {
        let out_vec = match mode {
            MeanOutputMode::MeanOnly => Vec::new(),
            MeanOutputMode::Residuals | MeanOutputMode::Contributions => vec![0.0_f64; m],
        };
        return Ok(MeanCoreOutput {
            mean: first,
            mean_lo: 0.0,
            err_bound: 0.0,
            values: out_vec,
        });
    }

    let max_abs = min_v.abs().max(max_v.abs());
    let span = max_v - min_v;

    if max_abs < MEAN_TINY_THRESHOLD {
        let scaled: Vec<f64> = values.iter().map(|&v| v * MEAN_TINY_SCALE_UP).collect();
        if let Some(res) = accurate_mean_core(&scaled, MEAN_TINY_SCALE_DOWN, mode)? {
            return Ok(res);
        }
    } else {
        if max_abs < 1.0e140
            && span > 1.0e-140
            && let Some(res) = accurate_mean_fast(values, plain_sum, max_abs, span, mode)?
        {
            return Ok(res);
        }
        if let Some(res) = accurate_mean_core(values, 1.0, mode)? {
            return Ok(res);
        }
    }

    // Overflow fallback for huge finite values (e.g. `[1.5e308, 1.5e308, -1.5e308]`).
    let scaled: Vec<f64> = values.iter().map(|&v| v * MEAN_HUGE_SCALE_DOWN).collect();
    accurate_mean_core(&scaled, MEAN_HUGE_SCALE_UP, mode)?.ok_or_else(|| {
        SoError::NumericalInstability(
            "accurate_mean: unable to evaluate mean safely in f64".to_owned(),
        )
    })
}

/// Compute the arithmetic mean of `values` using exact-fallback summation and [`two_sum`]
/// residual refinement so cancellation inputs such as `[2^60, 1, -2^60]` retain full accuracy.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if scaled evaluation fails.
pub fn accurate_mean(values: &[f64]) -> SoResult<f64> {
    Ok(accurate_mean_dispatch(values, MeanOutputMode::MeanOnly)?.mean)
}

/// Compute two-part `(mean + mean_lo)`, scalar rounding bound, and centered residuals
/// `residuals[i] = values[i] - mean` using [`two_sum`] refinement and exact zero handling on
/// constant inputs.
///
/// Shared by intercept-only OLS (`OlsModel::fit`), binary-treatment OLS (`OlsModel::estimate`),
/// and descriptive statistics.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values` is empty,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] if any residual overflows or underflows non-zero to zero.
pub fn accurate_mean_and_residuals(values: &[f64]) -> SoResult<MeanResidualsParts> {
    let out = accurate_mean_dispatch(values, MeanOutputMode::Residuals)?;
    Ok(MeanResidualsParts {
        mean: out.mean,
        mean_lo: out.mean_lo,
        err_bound: out.err_bound,
        residuals: out.values,
    })
}

/// Compute two-part `(mean + mean_lo)`, scalar rounding bound, and signed unit contributions
/// $c_i = (y_i - \bar y) / m$ for composable first-order inference (`so-stats::mean_estimate`
/// and single-column intercept OLS in `so-reg`).
///
/// Preserves the signed low-order component `mean_lo` so downstream subtractions, constant
/// shifts, and request-specific null tests (including CR0 when CR0 SE is orders of magnitude
/// smaller than HC0 SE) retain the exact center instead of silently rounding away `mean_lo`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values.len() < 2`,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::NumericalInstability`] on non-representable contributions.
pub fn mean_estimate_parts(values: &[f64]) -> SoResult<MeanEstimateParts> {
    if values.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "mean_estimate requires at least 2 selected units".to_owned(),
            required: 2,
            actual: values.len(),
        });
    }
    let out = accurate_mean_dispatch(values, MeanOutputMode::Contributions)?;
    Ok(MeanEstimateParts {
        mean: out.mean,
        mean_lo: out.mean_lo,
        err_bound: out.err_bound,
        contributions: out.values,
    })
}

/// Accumulate `values` into pre-allocated scratch buffers `out` and `comp` according to
/// dense zero-based group codes `codes[i] < out.len()`.
///
/// Uses a fast $O(N + G)$ Neumaier pass while monitoring per-group cancellation risk; any
/// group with high cancellation or intermediate overflow is automatically re-evaluated via
/// the exact 2176-bit superaccumulator so catastrophic and cross-bucket cancellation never
/// produce an unconfirmed zero or corrupted nonzero sum.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `values.len() != codes.len()` or
/// `out.len() != comp.len()`, [`SoError::InvalidInput`] if any code is `>= out.len()`,
/// [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if any group's true sum overflows `f64::MAX`.
pub fn group_sum_slice_coded_into(
    values: &[f64],
    codes: &[usize],
    out: &mut [f64],
    comp: &mut [NeumaierSum],
) -> SoResult<()> {
    if values.len() != codes.len() {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_slice_coded_into codes".to_owned(),
            expected: values.len(),
            actual: codes.len(),
        });
    }
    let n_groups = out.len();
    if comp.len() != n_groups {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_slice_coded_into compensation buffer".to_owned(),
            expected: n_groups,
            actual: comp.len(),
        });
    }

    sum_column(values.iter().copied(), codes, out, comp, 0)
}

// Cloning a slice iterator or a mapped index range lets us rescan the same
// column for cancellation without copying strided data into a temporary.
fn sum_column(
    values: impl Iterator<Item = f64> + Clone,
    codes: &[usize],
    out: &mut [f64],
    comp: &mut [NeumaierSum],
    offset: usize,
) -> SoResult<()> {
    let n_groups = out.len();
    comp.fill(NeumaierSum::new());
    for (index, (x, &code)) in values.clone().zip(codes).enumerate() {
        if !x.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "values".to_owned(),
                index: offset + index,
            });
        }
        let Some(state) = comp.get_mut(code) else {
            return Err(SoError::InvalidInput(format!(
                "group code {code} at index {index} is out of bounds for {n_groups} group(s)"
            )));
        };
        state.add(x).map_err(crate::map_error)?;
    }

    // Allocate a replay map only if at least one group needs exact summation.
    let mut replay = Vec::new();
    let mut flagged = 0;
    for (g, state) in comp.iter().enumerate() {
        if let Some(total) = state.finish() {
            out[g] = total;
        } else {
            if replay.is_empty() {
                replay.resize(n_groups, usize::MAX);
            }
            replay[g] = flagged;
            flagged += 1;
        }
    }
    if flagged > 0 {
        let mut exact = vec![ExactAccumulator::default(); flagged];
        for (x, &code) in values.zip(codes) {
            if let Some(acc) = exact.get_mut(replay[code]) {
                acc.add(x);
            }
        }
        for (g, &slot) in replay.iter().enumerate() {
            if let Some(acc) = exact.get(slot) {
                out[g] = acc.finalize_checked().ok_or_else(|| {
                    SoError::NumericalInstability(format!(
                        "one-way group sum overflowed at group {g}"
                    ))
                })?;
            }
        }
    }
    Ok(())
}

/// Sum rows of `values` ($n \times p$) by dense zero-based group codes `codes[i] < n_groups`,
/// returning a `(n_groups, p)` matrix with exact superaccumulator fallback on every column
/// (both contiguous column-major and strided layouts).
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `codes.len() != values.nrows()`,
/// [`SoError::InvalidInput`] if any code is `>= n_groups`, [`SoError::NonFiniteInput`] if
/// any entry of `values` is non-finite, or [`SoError::NumericalInstability`] if any group
/// sum genuinely overflows `f64::MAX`.
pub fn group_sum_rows_coded(
    values: MatRef<'_, f64>,
    codes: &[usize],
    n_groups: usize,
) -> SoResult<Mat<f64>> {
    let n = values.nrows();
    let p = values.ncols();
    if codes.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "group_sum_rows_coded codes".to_owned(),
            expected: n,
            actual: codes.len(),
        });
    }
    for (index, &code) in codes.iter().enumerate() {
        if code >= n_groups {
            return Err(SoError::InvalidInput(format!(
                "group code {code} at row {index} is out of bounds for {n_groups} group(s)"
            )));
        }
    }

    let mut out = Mat::<f64>::try_zeros(n_groups, p).map_err(crate::map_error)?;
    if n == 0 || p == 0 {
        return Ok(out);
    }

    let mut comp = vec![NeumaierSum::new(); n_groups];
    let columns = out
        .try_as_col_major_slice_mut()
        .ok_or_else(|| SoError::InvalidInput("expected column-major group output".to_owned()))?;
    for (j, sums) in columns.chunks_exact_mut(n_groups).enumerate() {
        let col = values.col(j).map_err(crate::map_error)?;
        if let Some(slice) = col.try_as_col_major_slice() {
            sum_column(slice.iter().copied(), codes, sums, &mut comp, j * n)?;
        } else {
            sum_column((0..n).map(|i| col[(i, 0)]), codes, sums, &mut comp, j * n)?;
        }
    }

    Ok(out)
}

/// Sum rows of `values` ($n \times p$) by arbitrary one-way group identifiers `groups`,
/// returning `(sorted_keys, group_sums)` where `sorted_keys` contains the distinct group
/// labels in deterministic ascending order and row `g` of `group_sums` is the accurate
/// sum of all rows belonging to `sorted_keys[g]`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `groups.len() != values.nrows()`,
/// [`SoError::NonFiniteInput`] if any entry of `values` is non-finite, or
/// [`SoError::NumericalInstability`] if any group sum genuinely overflows `f64::MAX`.
pub fn group_sum_rows(
    values: MatRef<'_, f64>,
    groups: &[usize],
) -> SoResult<(Vec<usize>, Mat<f64>)> {
    let n = values.nrows();
    if groups.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "group identifiers".to_owned(),
            expected: n,
            actual: groups.len(),
        });
    }

    let mut key_to_code: BTreeMap<usize, usize> = BTreeMap::new();
    for &gid in groups {
        key_to_code.entry(gid).or_insert(0);
    }

    let mut keys = Vec::with_capacity(key_to_code.len());
    for (code, (&key, slot)) in key_to_code.iter_mut().enumerate() {
        *slot = code;
        keys.push(key);
    }

    let mut codes = Vec::with_capacity(n);
    for &gid in groups {
        let Some(&code) = key_to_code.get(&gid) else {
            return Err(SoError::InvalidInput(format!(
                "missing indexed group key {gid}"
            )));
        };
        codes.push(code);
    }

    let sums = group_sum_rows_coded(values, &codes, keys.len())?;
    Ok((keys, sums))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{mat_from_row_major, mat_ref_row_major};

    #[test]
    fn neumaier_sum_handles_multi_tier_and_cross_bucket_cancellation() {
        // Classic 2-tier cancellation.
        assert_eq!(neumaier_sum(&[1.0, 1e16, 1.0, -1e16]).unwrap(), 2.0);
        assert_eq!(neumaier_sum(&[]).unwrap(), 0.0);

        // 3-tier catastrophic cancellation: A = 2^120, B = 2^60.
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        assert_eq!(neumaier_sum(&[a, b, 1.0, -b, -a]).unwrap(), 1.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a, 1.0]).unwrap(), 1.0);
        assert_eq!(neumaier_sum(&[a, b, 129.0, -b, -a]).unwrap(), 129.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a, 129.0]).unwrap(), 129.0);
        assert_eq!(neumaier_sum(&[a, b, -b, -a]).unwrap(), 0.0);

        // Round 2 P1 cross-bucket cancellation: A = 2^256, -A/2, -A/2, t = ±2^-950,
        // plus permutations, exact cancellation, and 1-ULP near-cancellation!
        let big = 2.0_f64.powi(256);
        let half = big / 2.0;
        let tiny = 2.0_f64.powi(-950);
        for t in [tiny, -tiny, f64::from_bits(1), -f64::from_bits(1), 0.0] {
            assert_eq!(neumaier_sum(&[big, -half, -half, t]).unwrap(), t);
            assert_eq!(neumaier_sum(&[t, -half, big, -half]).unwrap(), t);
            assert_eq!(neumaier_sum(&[-half, t, -half, big]).unwrap(), t);
        }
        // 1-ULP near-cancellation at 2^255: big - half - half.next_down() + tiny
        // = ulp(half)/2 + tiny = 2^202 + 2^-950 -> rounds to 2^202!
        let near = (-half).next_up(); // -2^255 + 2^202 (closer to 0 by 1 ULP of 2^254 = 2^202)
        assert_eq!(
            neumaier_sum(&[big, -half, near, tiny]).unwrap(),
            2.0_f64.powi(202)
        );
        // Exact halfway tie breaking with tiny positive/negative tail on ExactAccumulator:
        let ulp_half = 2.0_f64.powi(-53);
        let run_exact = |vals: &[f64]| -> f64 {
            let mut acc = ExactAccumulator::default();
            for &v in vals {
                acc.add(v);
            }
            acc.finalize_checked().unwrap()
        };
        assert_eq!(run_exact(&[1.0, ulp_half, tiny]), 1.0_f64.next_up());
        assert_eq!(run_exact(&[1.0, ulp_half, -tiny]), 1.0);
        assert_eq!(run_exact(&[1.0, ulp_half]), 1.0); // round-to-even

        // Intermediate overflow cancelling back to exact subnormal.
        let min_sub = f64::from_bits(1);
        assert_eq!(
            neumaier_sum(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, min_sub]).unwrap(),
            min_sub
        );

        // True overflow still errors.
        assert!(matches!(
            neumaier_sum(&[f64::MAX, f64::MAX]),
            Err(SoError::NumericalInstability(_))
        ));
        assert!(matches!(
            neumaier_sum(&[1.0, f64::NAN]),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
    }

    #[test]
    fn group_sum_survives_severe_and_cross_bucket_cancellation_across_all_paths() {
        let a = 2.0_f64.powi(120);
        let b = 2.0_f64.powi(60);
        let big = 2.0_f64.powi(256);
        let half = big / 2.0;
        let tiny = 2.0_f64.powi(-950);

        // Case 1: 3-tier A = 2^120, B = 2^60 across slice, contiguous matrix, strided matrix.
        for unit in [1.0_f64, 129.0_f64, 0.0_f64] {
            let perms = [
                vec![a, b, unit, -b, -a, -a, -b, -unit, b, a],
                vec![a, b, -b, -a, unit, -a, -b, b, a, -unit],
            ];
            let codes = [0usize, 0, 0, 0, 0, 1, 1, 1, 1, 1];
            for vals in &perms {
                let mut out = [0.0; 2];
                let mut comp = [linearspan::NeumaierSum::new(); 2];
                group_sum_slice_coded_into(vals, &codes, &mut out, &mut comp).unwrap();
                assert_eq!(out, [unit, -unit]);

                let mut row_data = Vec::with_capacity(20);
                for &v in vals {
                    row_data.push(v);
                    row_data.push(-v);
                }
                let strided = mat_ref_row_major(&row_data, 10, 2).unwrap();
                let owned = mat_from_row_major(&row_data, 10, 2).unwrap();
                let sums_contig = group_sum_rows_coded(owned.as_ref(), &codes, 2).unwrap();
                let sums_strided = group_sum_rows_coded(strided, &codes, 2).unwrap();
                assert_eq!(sums_contig[(0, 0)], unit);
                assert_eq!(sums_contig[(1, 0)], -unit);
                assert_eq!(sums_strided, sums_contig);
            }
        }

        // Case 2: Cross-bucket [2^256, -2^255, -2^255, ±2^-950] across slice, contiguous & strided.
        for t in [tiny, -tiny, 0.0] {
            let perms = [
                vec![big, -half, -half, t, -big, half, half, -t],
                vec![t, -half, big, -half, -t, half, -big, half],
            ];
            let codes = [0usize, 0, 0, 0, 1, 1, 1, 1];
            for vals in &perms {
                let mut out = [0.0; 2];
                let mut comp = [linearspan::NeumaierSum::new(); 2];
                group_sum_slice_coded_into(vals, &codes, &mut out, &mut comp).unwrap();
                assert_eq!(out, [t, -t]);

                let mut row_data = Vec::with_capacity(16);
                for &v in vals {
                    row_data.push(v);
                    row_data.push(-v);
                }
                let strided = mat_ref_row_major(&row_data, 8, 2).unwrap();
                let owned = mat_from_row_major(&row_data, 8, 2).unwrap();
                let sums_c = group_sum_rows_coded(owned.as_ref(), &codes, 2).unwrap();
                let sums_s = group_sum_rows_coded(strided, &codes, 2).unwrap();
                assert_eq!(sums_c[(0, 0)], t);
                assert_eq!(sums_c[(1, 0)], -t);
                assert_eq!(sums_s, sums_c);
            }
        }
    }

    #[test]
    fn group_sum_slice_and_rows_match_exact_and_strided_layouts() {
        let vals = [1.0, 1e16, -2.0, 1.0, 5.0, -1e16];
        let codes = [0, 0, 1, 0, 1, 0];
        let mut out = [0.0; 2];
        let mut comp = [linearspan::NeumaierSum::new(); 2];
        group_sum_slice_coded_into(&vals, &codes, &mut out, &mut comp).unwrap();
        assert_eq!(out, [2.0, 3.0]);

        let row_data = [
            1.0, 10.0, // g = 8
            1e16, -3.0, // g = 8
            -2.0, 4.0, // g = 2
            1.0, 2.0, // g = 8
            5.0, 6.0, // g = 2
            -1e16, 1.0, // g = 8
        ];
        let strided = mat_ref_row_major(&row_data, 6, 2).unwrap();
        let owned = mat_from_row_major(&row_data, 6, 2).unwrap();
        let raw_groups = [8, 8, 2, 8, 2, 8];

        let (keys_s, sums_s) = group_sum_rows(strided, &raw_groups).unwrap();
        let (keys_o, sums_o) = group_sum_rows(owned.as_ref(), &raw_groups).unwrap();
        assert_eq!(keys_s, vec![2, 8]);
        assert_eq!(keys_o, vec![2, 8]);
        assert_eq!(sums_s[(0, 0)], 3.0);
        assert_eq!(sums_s[(0, 1)], 10.0);
        assert_eq!(sums_s[(1, 0)], 2.0);
        assert_eq!(sums_s[(1, 1)], 10.0);
        assert_eq!(sums_s, sums_o);
    }

    #[test]
    fn group_columns_reset_exact_state_and_report_logical_offsets() {
        let data = [1e30, 2., 1., 3., -1e30, 4.];
        let codes = [0; 3];
        let view = mat_ref_row_major(&data, 3, 2).unwrap();
        let sums = group_sum_rows_coded(view, &codes, 2).unwrap();
        assert_eq!(crate::mat_to_row_major(sums.as_ref()), [1., 9., 0., 0.]);
        assert!(matches!(
            group_sum_rows_coded(view, &codes, usize::MAX),
            Err(SoError::InvalidInput(_))
        ));
        let mut bad = data;
        bad[1] = f64::NAN;
        let view = mat_ref_row_major(&bad, 3, 2).unwrap();
        assert!(matches!(
            group_sum_rows_coded(view, &codes, 2),
            Err(SoError::NonFiniteInput { index: 3, .. })
        ));
    }

    #[test]
    fn group_sum_rejects_mismatched_and_invalid_inputs() {
        let mut out = [0.0; 2];
        let mut comp = [linearspan::NeumaierSum::new(); 2];
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, 2.0], &[0], &mut out, &mut comp),
            Err(SoError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, 2.0], &[0, 2], &mut out, &mut comp),
            Err(SoError::InvalidInput(_))
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[1.0, f64::INFINITY], &[0, 1], &mut out, &mut comp),
            Err(SoError::NonFiniteInput { index: 1, .. })
        ));
        assert!(matches!(
            group_sum_slice_coded_into(&[f64::MAX, f64::MAX], &[0, 0], &mut out, &mut comp),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn accurate_mean_twosum_cancellation_and_precision_guard() {
        // TwoSum exactness on non-overflowing cancellation input.
        let big = 2.0_f64.powi(60);
        let (hi, lo) = two_sum(big, -1.0 / 3.0);
        assert_eq!(hi, big);
        assert_eq!(lo, -1.0 / 3.0);

        // Severe cancellation across all permutations returns exact 1/3 within 1 ULP.
        for y in [[big, 1.0, -big], [-big, big, 1.0], [1.0, -big, big]] {
            let mu = accurate_mean(&y).unwrap();
            assert!((mu - 1.0 / 3.0).abs() <= f64::EPSILON, "got {mu:?}");
            let parts = mean_estimate_parts(&y).unwrap();
            assert!((parts.mean - 1.0 / 3.0).abs() <= f64::EPSILON);
            assert_eq!(parts.contributions.len(), 3);
        }

        // Constants (including non-dyadic 0.1) produce exact zero residuals and contributions.
        for val in [1.0, 0.1, 1e308] {
            let res_parts = accurate_mean_and_residuals(&[val; 3]).unwrap();
            assert_eq!(res_parts.mean, val);
            assert_eq!(res_parts.mean_lo, 0.0);
            assert_eq!(res_parts.err_bound, 0.0);
            assert_eq!(res_parts.residuals, vec![0.0; 3]);
            let est_parts = mean_estimate_parts(&[val; 3]).unwrap();
            assert_eq!(est_parts.mean, val);
            assert_eq!(est_parts.mean_lo, 0.0);
            assert_eq!(est_parts.err_bound, 0.0);
            assert_eq!(est_parts.contributions, vec![0.0; 3]);
        }

        // Unrepresentable f64 center (2^53 + 1) preserves signed low-order limb `mean_lo = 1.0`
        // and tight error bound so downstream arithmetic and null tests retain full accuracy.
        let b = 2.0_f64.powi(53);
        let p4 = mean_estimate_parts(&[b, b + 2.0, b, b + 2.0]).unwrap();
        assert_eq!(p4.mean, b);
        assert_eq!(p4.mean_lo, 1.0);
        assert!(p4.err_bound <= 1e-14);
        assert_eq!(p4.contributions, vec![-0.25, 0.25, -0.25, 0.25]);

        let p_lo = mean_estimate_parts(&[b + 2.0, b + 4.0]).unwrap();
        let p_hi = mean_estimate_parts(&[b + 4.0, b + 6.0]).unwrap();
        let ((diff_hi, diff_lo), step_err) =
            dd_add_with_err(p_hi.mean, p_hi.mean_lo, -p_lo.mean, -p_lo.mean_lo).unwrap();
        assert_eq!(diff_hi, 2.0);
        assert_eq!(diff_lo, 0.0);
        assert_eq!(step_err, 0.0);

        // Two-part addition captures 3rd-order truncation error exactly and handles ±f64::MAX.
        let q = 2.0_f64.powi(-53);
        let ((s_hi, s_lo), e0) = dd_add_with_err(1.0, q, -1.0, 0.0).unwrap();
        assert_eq!(s_hi, q);
        assert_eq!(s_lo, 0.0);
        assert_eq!(e0, 0.0);

        let ((t_hi, t_lo), e3) = dd_add_with_err(big, q, 1.0, 0.0).unwrap();
        assert_eq!(t_hi, big);
        assert_eq!(t_lo, 1.0);
        assert_eq!(e3, q);

        let ((m_hi, m_lo), em) = dd_add_with_err(-f64::MAX, 0.0, 1.0, 0.0).unwrap();
        assert_eq!(m_hi, -f64::MAX);
        assert_eq!(m_lo, 1.0);
        assert_eq!(em, 0.0);

        assert!(matches!(
            dd_add_with_err(f64::MAX, 0.0, f64::MAX, 0.0),
            Err(SoError::NumericalInstability(_))
        ));
        // Representable shifted center (2^53 + 2) succeeds with exact contributions.
        let rep = mean_estimate_parts(&[b, b + 4.0, b, b + 4.0]).unwrap();
        assert_eq!(rep.mean, b + 2.0);
        assert_eq!(rep.mean_lo, 0.0);
        assert_eq!(rep.contributions, vec![-0.5, 0.5, -0.5, 0.5]);

        // Huge overflow-prone mix stays finite for mean and contributions.
        let huge = mean_estimate_parts(&[1.5e308, 1.5e308, -1.5e308]).unwrap();
        assert!((huge.mean - 5e307).abs() <= 1e293);
        assert!(huge.contributions.iter().all(|v| v.is_finite()));

        // Subnormal nonzero-to-zero contribution underflow fails explicitly.
        assert!(matches!(
            mean_estimate_parts(&[0.0, f64::from_bits(1)]),
            Err(SoError::NumericalInstability(_))
        ));
    }

    #[test]
    fn accurate_mean_fast_matches_exact_accumulator_across_shifts_scales_and_errors() {
        // Non-homologous reference using the 2176-bit ExactAccumulator directly.
        let exact_ref = |xs: &[f64]| -> (f64, Vec<f64>) {
            let mut acc = ExactAccumulator::new();
            for &v in xs {
                acc.add(v);
            }
            let sum = acc.finalize_checked().unwrap();
            let nf = xs.len() as f64;
            let m0 = sum / nf;
            let mut corr = ExactAccumulator::new();
            for &v in xs {
                let (h, l) = two_sum(v, -m0);
                corr.add(h);
                corr.add(l);
            }
            let delta = corr.finalize_checked().unwrap() / nf;
            let mu = m0 + delta;
            let mut contribs = Vec::with_capacity(xs.len());
            for &v in xs {
                let mut r_acc = ExactAccumulator::new();
                let (h, l) = two_sum(v, -m0);
                r_acc.add(h);
                r_acc.add(l);
                r_acc.add(-delta);
                contribs.push(r_acc.finalize_checked().unwrap() / nf);
            }
            (mu, contribs)
        };

        // 1. Ordinary 1,503-element (non-multiple of 4) autocorrelated series.
        let n = 1_503usize;
        let mut base = Vec::with_capacity(n);
        let mut cur = 0.0_f64;
        for i in 0..n {
            let eps = ((i as f64) * 0.731_9).sin() + 0.35 * ((i as f64) * 1.913_7).cos();
            cur = 0.6 * cur + eps;
            base.push(1.5 + cur);
        }
        let (ref_mu, ref_c) = exact_ref(&base);
        let parts = mean_estimate_parts(&base).unwrap();
        let res_parts = accurate_mean_and_residuals(&base).unwrap();
        assert!((parts.mean - ref_mu).abs() <= 2.0 * f64::EPSILON * ref_mu.abs());
        assert!(
            (accurate_mean(&base).unwrap() - ref_mu).abs() <= 2.0 * f64::EPSILON * ref_mu.abs()
        );
        assert_eq!(parts.contributions.len(), n);
        for i in 0..n {
            let diff = (parts.contributions[i] - ref_c[i]).abs();
            assert!(
                diff <= 8.0 * f64::EPSILON * ref_c[i].abs().max(1.0 / (n as f64)),
                "base contrib mismatch at {i}: got={}, ref={}, diff={diff:.3e}",
                parts.contributions[i],
                ref_c[i]
            );
            let r_diff = (res_parts.residuals[i] / (n as f64) - ref_c[i]).abs();
            assert!(r_diff <= 8.0 * f64::EPSILON * ref_c[i].abs().max(1.0 / (n as f64)));
        }

        // 2. Large shifts (+1e7, +2^24, +2^48) preserve exact two-part center and contributions.
        for shift in [1.0e7_f64, 16_777_216.0_f64, 2.0_f64.powi(48)] {
            let shifted: Vec<f64> = base.iter().map(|&v| v + shift).collect();
            let (s_mu, s_c) = exact_ref(&shifted);
            let s_parts = mean_estimate_parts(&shifted).unwrap();
            assert!(
                (s_parts.mean - s_mu).abs() <= 2.0 * f64::EPSILON * s_mu.abs(),
                "shift={shift:e}: got={}, ref={s_mu}",
                s_parts.mean
            );
            for i in 0..n {
                let diff = (s_parts.contributions[i] - s_c[i]).abs();
                assert!(
                    diff <= 16.0 * f64::EPSILON * s_c[i].abs().max(1.0 / (n as f64)),
                    "shift={shift:e} contrib mismatch at {i}: diff={diff:.3e}"
                );
            }
        }

        // 3. Extreme normal scales (1e-140, 1e140) and subnormal scale (2^-1030).
        for scale in [1.0e-140_f64, 1.0e140_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
            let s_parts = mean_estimate_parts(&scaled).unwrap();
            assert!((s_parts.mean / (ref_mu * scale) - 1.0).abs() <= 1e-14);
            for i in 0..n {
                let err = (s_parts.contributions[i] - ref_c[i] * scale).abs();
                assert!(err <= 1e-13 * scale);
            }
        }
        let sub = f64::from_bits(1_u64 << 44); // 2^-1030 (subnormal)
        assert!(sub.is_subnormal());
        let sub_xs = [sub, 3.0 * sub, 5.0 * sub, 7.0 * sub];
        let sub_parts = mean_estimate_parts(&sub_xs).unwrap();
        assert!((sub_parts.mean / (4.0 * sub) - 1.0).abs() < 1e-6);

        // 4. Exact zero mean and non-finite exact-index rejections.
        let zero_mean = [-3.0, -1.0, 1.0, 3.0, -2.0, 2.0];
        let zm = mean_estimate_parts(&zero_mean).unwrap();
        assert_eq!(zm.mean, 0.0);
        assert_eq!(zm.mean_lo, 0.0);

        let mut with_nan = base.clone();
        with_nan[777] = f64::NAN;
        assert!(matches!(
            mean_estimate_parts(&with_nan),
            Err(SoError::NonFiniteInput { index: 777, .. })
        ));
        let mut with_inf = base.clone();
        with_inf[1_501] = f64::NEG_INFINITY;
        assert!(matches!(
            mean_estimate_parts(&with_inf),
            Err(SoError::NonFiniteInput { index: 1_501, .. })
        ));
    }
}
