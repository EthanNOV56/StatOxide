//! Statistical Process Control (SPC), Multivariate Quality Control, Process Capability,
//! and Measurement Systems Analysis (Gage R&R):
//!
//! - Exact `1e-14` unbiasing constants [`spc_constants`] ($c_4, d_2, d_3, A_2, A_3, B_3, B_4, D_3, D_4$)
//!   via `ndtri_exp`-bracketed 64-point Gauss–Legendre quadrature (accurate up to $n = 100{,}000$).
//! - Shewhart variable & attribute charts (`xbar_r_chart`, `xbar_s_chart`, `i_mr_chart`,
//!   `p_chart`, `np_chart`, `c_chart`, `u_chart`) plus `Qcc` / `WesternElectric` / `Nelson`
//!   run rules ([`evaluate_spc_rules`]).
//! - Time-weighted charts (`ewma_chart`, two-sided tabular `cusum_chart`).
//! - Multivariate charts (`hotelling_t2_chart` Phase I/II individuals & subgrouped,
//!   Lowry–Woodall `mewma_chart`).
//! - Process capability (`process_capability`: $C_p, C_{pl}, C_{pu}, C_{pk}, C_{pm}, P_p, P_{pk}$
//!   with exact $\chi^2$, Bissell, and Chou–Owen–Borrego noncentral-$t$ confidence intervals).
//! - Balanced two-way crossed ANOVA Gage R&R (`gage_rr_anova`) with AIAG interaction pooling
//!   and `ndc`.
//!
//! Matches R `qcc`, Montgomery (2019), and AIAG MSA 4th edition.

use std::f64::consts::{LN_10, PI, SQRT_2};

use serde::{Deserialize, Serialize};
use so_core::{
    ConfInt, SoError, SoResult, validate_finite_slice, validate_non_empty, validate_positive,
};
use so_dist::{Beta, ChiSquared, ContinuousDist, FisherF};
use so_linalg::{EquilibratedCholesky, Mat, MatRef, symmetrize, validate_finite_mat};
use so_optim::brent_root;
use so_special::{
    NeumaierSum, gauss_legendre_nodes_weights, lgamma, log_ndtr, log_norm_sf, logsubexp, nct_cdf,
    ndtri_exp, norm_cdf, norm_ppf, norm_sf,
};

use crate::descriptive::{mean, std_dev, validate_alpha, validate_finite_scalar};

// ============================================================================
// 1. Exact Unbiasing Constants (ndtri_exp-Bracketed 64-pt GL)
// ============================================================================

/// Normal-theory SPC unbiasing constants and 3-sigma Shewhart control-chart factors
/// for subgroup size $n \ge 2$, returned by [`spc_constants`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpcConstants {
    /// Subgroup size $n \ge 2$.
    pub n: usize,
    /// Sample standard deviation unbiasing constant $c_4(n)$.
    pub c4: f64,
    /// Sample range mean constant $d_2(n) = \mathbb{E}\[W\]$.
    pub d2: f64,
    /// Sample range standard deviation constant $d_3(n) = \sqrt{\operatorname{Var}(W)}$.
    pub d3: f64,
    /// $\bar{X}$-chart range factor $A_2 = 3 / (d_2 \sqrt{n})$.
    pub a2: f64,
    /// $\bar{X}$-chart SD factor $A_3 = 3 / (c_4 \sqrt{n})$.
    pub a3: f64,
    /// $S$-chart lower control limit factor $B_3 = \max(0, 1 - 3\sqrt{1 - c_4^2}/c_4)$.
    pub b3: f64,
    /// $S$-chart upper control limit factor $B_4 = 1 + 3\sqrt{1 - c_4^2}/c_4$.
    pub b4: f64,
    /// $R$-chart lower control limit factor $D_3 = \max(0, 1 - 3 d_3 / d_2)$.
    pub d3_factor: f64,
    /// $R$-chart upper control limit factor $D_4 = 1 + 3 d_3 / d_2$.
    pub d4_factor: f64,
}

/// Log standard normal density $\ln \phi(z) = -\frac{1}{2} z^2 - \frac{1}{2}\ln(2\pi)$.
#[inline]
fn log_std_normal_pdf(z: f64) -> f64 {
    -0.5 * z * z - 0.5 * (2.0 * PI).ln()
}

/// Cancellation-free $\ln(\Phi(y) - \Phi(x))$ for $x < y$ across interior and extreme tails.
#[inline]
fn log_normal_cdf_diff(x: f64, y: f64) -> f64 {
    if x >= y {
        return f64::NEG_INFINITY;
    }
    if x <= 0.0 && y >= 0.0 {
        let tail = norm_sf(y) + norm_cdf(x);
        if tail >= 1.0 {
            f64::NEG_INFINITY
        } else {
            (-tail).ln_1p()
        }
    } else if x > 0.0 {
        let d = norm_sf(x) - norm_sf(y);
        if d > 1e-300 {
            d.ln()
        } else {
            logsubexp(log_norm_sf(x), log_norm_sf(y))
        }
    } else {
        let d = norm_cdf(y) - norm_cdf(x);
        if d > 1e-300 {
            d.ln()
        } else {
            logsubexp(log_ndtr(y), log_ndtr(x))
        }
    }
}

/// Compute exact SPC unbiasing constants ($c_4, d_2, d_3$) and Shewhart control-chart
/// factors ($A_2, A_3, B_3, B_4, D_3, D_4$) for any subgroup size $n \ge 2$ without lookup tables.
///
/// Uses `ndtri_exp`-bracketed 64-point Gauss–Legendre quadrature over the effective support
/// `\[y_lo, y_hi\]` of $X_{(n)}$, achieving $\le 10^{-14}$ accuracy across $n = 2..1000$ and
/// $\le 10^{-12}$ up to $n = 100{,}000$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $n < 2$.
pub fn spc_constants(n: usize) -> SoResult<SpcConstants> {
    if n < 2 {
        return Err(SoError::InvalidInput(format!(
            "spc_constants: subgroup size n must be >= 2, got {n}"
        )));
    }
    let nf = n as f64;
    let c4 = (2.0 / (nf - 1.0)).sqrt() * (lgamma(0.5 * nf) - lgamma(0.5 * (nf - 1.0))).exp();

    let (d2, d3) = if n == 2 {
        let d2_exact = 2.0 / PI.sqrt();
        let d3_exact = (2.0 - 4.0 / PI).sqrt();
        (d2_exact, d3_exact)
    } else {
        let log_eps = -20.0 * LN_10;
        let y_lo = ndtri_exp(log_eps / nf);
        let y_hi = -ndtri_exp(log_eps - nf.ln());
        let (gl_t, gl_w) = gauss_legendre_nodes_weights(64);
        let half_y = 0.5 * (y_hi - y_lo);
        let mid_y = 0.5 * (y_hi + y_lo);
        let ln_n = nf.ln();

        // 1D 64-pt GL on [y_lo, y_hi] for mu_max = E[X_(n)] and centered Var(X_(n)).
        let mut y_nodes = [0.0_f64; 64];
        let mut fn_vals = [0.0_f64; 64];
        let mut wy_vals = [0.0_f64; 64];
        let mut mu_acc = NeumaierSum::new();

        for i in 0..64 {
            let y = mid_y + half_y * gl_t[i];
            let wy = half_y * gl_w[i];
            let log_fn = ln_n + log_std_normal_pdf(y) + (nf - 1.0) * log_ndtr(y);
            let f_val = if log_fn > -740.0 { log_fn.exp() } else { 0.0 };
            y_nodes[i] = y;
            fn_vals[i] = f_val;
            wy_vals[i] = wy;
            mu_acc.add(wy * y * f_val);
        }
        let mu_max = mu_acc.sum();
        let d2_val = 2.0 * mu_max;

        let mut var_acc = NeumaierSum::new();
        for i in 0..64 {
            let dy = y_nodes[i] - mu_max;
            var_acc.add(wy_vals[i] * dy * dy * fn_vals[i]);
        }
        let var_max = var_acc.sum();

        // 2D 64x64-pt GL for centered Cov(X_(1), X_(n)).
        let ln_nn1 = ln_n + (nf - 1.0).ln();
        let nm2 = nf - 2.0;
        let x_lo_fixed = -y_hi;
        let x_hi_cap = -y_lo;
        let mut cov_acc = NeumaierSum::new();

        for i in 0..64 {
            let y = y_nodes[i];
            let x_hi = y.min(x_hi_cap);
            if x_hi <= x_lo_fixed {
                continue;
            }
            let half_x = 0.5 * (x_hi - x_lo_fixed);
            let mid_x = 0.5 * (x_hi + x_lo_fixed);
            let log_phi_y = log_std_normal_pdf(y);
            let dy = y - mu_max;
            let mut inner = NeumaierSum::new();
            for j in 0..64 {
                let x = mid_x + half_x * gl_t[j];
                let log_diff = log_normal_cdf_diff(x, y);
                if !log_diff.is_finite() {
                    continue;
                }
                let log_joint = ln_nn1 + log_std_normal_pdf(x) + log_phi_y + nm2 * log_diff;
                if log_joint > -740.0 {
                    inner.add(half_x * gl_w[j] * (x + mu_max) * log_joint.exp());
                }
            }
            cov_acc.add(wy_vals[i] * dy * inner.sum());
        }
        let cov_1n = cov_acc.sum();
        let d3_val = (2.0 * var_max - 2.0 * cov_1n).max(0.0).sqrt();
        (d2_val, d3_val)
    };

    let sqrt_n = nf.sqrt();
    let a2 = 3.0 / (d2 * sqrt_n);
    let a3 = 3.0 / (c4 * sqrt_n);
    let b_delta = (3.0 * (1.0 - c4 * c4).max(0.0).sqrt()) / c4;
    let b3 = (1.0 - b_delta).max(0.0);
    let b4 = 1.0 + b_delta;
    let d_delta = (3.0 * d3) / d2;
    let d3_factor = (1.0 - d_delta).max(0.0);
    let d4_factor = 1.0 + d_delta;

    Ok(SpcConstants {
        n,
        c4,
        d2,
        d3,
        a2,
        a3,
        b3,
        b4,
        d3_factor,
        d4_factor,
    })
}

// ============================================================================
// 2. Shewhart Control Charts & Run Rules
// ============================================================================

/// Run-rule preset evaluated by [`evaluate_spc_rules`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpcRulePreset {
    /// R `qcc` default: Rule 1 (`|z| > 3`) and Rule 2 (7 consecutive same-side points).
    Qcc,
    /// Western Electric handbook rules: Rule 1 (`|z| > 3`), Rule 2 (8 same-side),
    /// Rule 5 (2 of 3 beyond `±2 sigma`), Rule 6 (4 of 5 beyond `±1 sigma`).
    WesternElectric,
    /// Complete Nelson 1984 8-rule suite (Rules 1–8).
    #[default]
    Nelson,
}

/// Individual run-rule violation reported by [`evaluate_spc_rules`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpcRuleViolation {
    /// Zero-based subgroup / time index where the rule triggers.
    pub index: usize,
    /// Rule number (`1..=8`, matching Nelson numbering).
    pub rule: u8,
}

/// Evaluate Shewhart run rules (`Qcc`, `WesternElectric`, or `Nelson` Rules 1–8) on
/// plotted statistics `values`, centerlines `center`, and 1-sigma scales `sigma`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if slice lengths differ,
/// [`SoError::InsufficientObservations`] if slices are empty, [`SoError::NonFiniteInput`] on
/// non-finite values, or [`SoError::InvalidInput`] if any `sigma[t] < 0`.
pub fn evaluate_spc_rules(
    values: &[f64],
    center: &[f64],
    sigma: &[f64],
    preset: SpcRulePreset,
) -> SoResult<Vec<SpcRuleViolation>> {
    validate_non_empty("values", values)?;
    if center.len() != values.len() || sigma.len() != values.len() {
        return Err(SoError::DimensionMismatch {
            context: "evaluate_spc_rules".to_owned(),
            expected: values.len(),
            actual: if center.len() != values.len() {
                center.len()
            } else {
                sigma.len()
            },
        });
    }
    validate_finite_slice("values", values)?;
    validate_finite_slice("center", center)?;
    validate_finite_slice("sigma", sigma)?;
    for (idx, &s) in sigma.iter().enumerate() {
        if s < 0.0 {
            return Err(SoError::InvalidInput(format!(
                "evaluate_spc_rules: sigma[{idx}] must be >= 0, got {s}"
            )));
        }
    }

    let n = values.len();
    let mut z = Vec::with_capacity(n);
    for i in 0..n {
        let diff = values[i] - center[i];
        let zi = if sigma[i] > 0.0 {
            diff / sigma[i]
        } else if diff == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(diff)
        };
        z.push(zi);
    }

    let same_side_len = match preset {
        SpcRulePreset::Qcc => 7usize,
        SpcRulePreset::WesternElectric => 8usize,
        SpcRulePreset::Nelson => 9usize,
    };

    let mut violations = Vec::new();
    for i in 0..n {
        // Rule 1: |z_i| > 3
        if z[i].abs() > 3.0 {
            violations.push(SpcRuleViolation { index: i, rule: 1 });
        }
        // Rule 2: k consecutive points on same side of center
        if i + 1 >= same_side_len {
            let win = &z[(i + 1 - same_side_len)..=i];
            if win.iter().all(|&v| v > 0.0) || win.iter().all(|&v| v < 0.0) {
                violations.push(SpcRuleViolation { index: i, rule: 2 });
            }
        }
        if matches!(preset, SpcRulePreset::Nelson) {
            // Rule 3: 6 points steadily increasing or decreasing
            if i >= 5 {
                let win = &z[(i - 5)..=i];
                let inc = win.windows(2).all(|w| w[1] > w[0]);
                let dec = win.windows(2).all(|w| w[1] < w[0]);
                if inc || dec {
                    violations.push(SpcRuleViolation { index: i, rule: 3 });
                }
            }
            // Rule 4: 14 points alternating up and down
            if i >= 13 {
                let win = &z[(i - 13)..=i];
                let mut alt = true;
                let mut prev_dir = 0i8;
                for w in win.windows(2) {
                    let dir = if w[1] > w[0] {
                        1
                    } else if w[1] < w[0] {
                        -1
                    } else {
                        0
                    };
                    if dir == 0 || (prev_dir != 0 && dir == prev_dir) {
                        alt = false;
                        break;
                    }
                    prev_dir = dir;
                }
                if alt {
                    violations.push(SpcRuleViolation { index: i, rule: 4 });
                }
            }
        }
        if matches!(
            preset,
            SpcRulePreset::WesternElectric | SpcRulePreset::Nelson
        ) {
            // Rule 5: 2 of 3 consecutive points same side > 2 sigma
            if i >= 2 {
                let win = &z[(i - 2)..=i];
                let pos = win.iter().filter(|&&v| v > 2.0).count();
                let neg = win.iter().filter(|&&v| v < -2.0).count();
                if pos >= 2 || neg >= 2 {
                    violations.push(SpcRuleViolation { index: i, rule: 5 });
                }
            }
            // Rule 6: 4 of 5 consecutive points same side > 1 sigma
            if i >= 4 {
                let win = &z[(i - 4)..=i];
                let pos = win.iter().filter(|&&v| v > 1.0).count();
                let neg = win.iter().filter(|&&v| v < -1.0).count();
                if pos >= 4 || neg >= 4 {
                    violations.push(SpcRuleViolation { index: i, rule: 6 });
                }
            }
        }
        if matches!(preset, SpcRulePreset::Nelson) {
            // Rule 7: 15 consecutive points within ±1 sigma
            if i >= 14 && z[(i - 14)..=i].iter().all(|&v| v.abs() < 1.0) {
                violations.push(SpcRuleViolation { index: i, rule: 7 });
            }
            // Rule 8: 8 consecutive points beyond ±1 sigma (either side)
            if i >= 7 && z[(i - 7)..=i].iter().all(|&v| v.abs() > 1.0) {
                violations.push(SpcRuleViolation { index: i, rule: 8 });
            }
        }
    }

    Ok(violations)
}

/// Single Shewhart control chart result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShewhartChartResult {
    /// Plotted subgroup statistics.
    pub values: Vec<f64>,
    /// Process centerline.
    pub center: f64,
    /// Lower control limit at each point.
    pub lcl: Vec<f64>,
    /// Upper control limit at each point.
    pub ucl: Vec<f64>,
    /// Estimated process standard deviation (or chart scale parameter).
    pub sigma_hat: f64,
    /// Indices of points violating `values[i] < lcl[i]` or `values[i] > ucl[i]`.
    pub out_of_control: Vec<usize>,
}

/// Paired location + dispersion Shewhart chart result (`Xbar-R`, `Xbar-S`, `I-MR`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualShewhartResult {
    /// Location chart ($\bar{X}$ or $I$).
    pub primary: ShewhartChartResult,
    /// Dispersion chart ($R$, $S$, or $\mathrm{MR}$).
    pub dispersion: ShewhartChartResult,
}

fn find_ooc(values: &[f64], lcl: &[f64], ucl: &[f64]) -> Vec<usize> {
    values
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v < lcl[i] || v > ucl[i]).then_some(i))
        .collect()
}

/// Shewhart $\bar{X}\text{-}R$ control chart on $m \ge 1$ subgroups of size $n \ge 2$
/// (each row of `subgroups` is one subgroup).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `subgroups.nrows() == 0`,
/// [`SoError::InvalidInput`] if `subgroups.ncols() < 2`, or [`SoError::NonFiniteInput`].
pub fn xbar_r_chart(subgroups: MatRef<'_, f64>) -> SoResult<DualShewhartResult> {
    let m = subgroups.nrows();
    let n = subgroups.ncols();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "xbar_r_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n < 2 {
        return Err(SoError::InvalidInput(format!(
            "xbar_r_chart: subgroup size must be >= 2, got {n}"
        )));
    }
    validate_finite_mat("subgroups", subgroups)?;
    let cst = spc_constants(n)?;

    let mut xbars = Vec::with_capacity(m);
    let mut ranges = Vec::with_capacity(m);
    let inv_n = 1.0 / (n as f64);
    for i in 0..m {
        let mut s = NeumaierSum::new();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for j in 0..n {
            let v = subgroups[(i, j)];
            s.add(v);
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
        xbars.push(s.sum() * inv_n);
        ranges.push(hi - lo);
    }

    let x_dbar = mean(&xbars)?;
    let r_bar = mean(&ranges)?;
    let sigma_hat = r_bar / cst.d2;

    let x_lcl = vec![x_dbar - cst.a2 * r_bar; m];
    let x_ucl = vec![x_dbar + cst.a2 * r_bar; m];
    let r_lcl = vec![cst.d3_factor * r_bar; m];
    let r_ucl = vec![cst.d4_factor * r_bar; m];

    Ok(DualShewhartResult {
        primary: ShewhartChartResult {
            out_of_control: find_ooc(&xbars, &x_lcl, &x_ucl),
            values: xbars,
            center: x_dbar,
            lcl: x_lcl,
            ucl: x_ucl,
            sigma_hat,
        },
        dispersion: ShewhartChartResult {
            out_of_control: find_ooc(&ranges, &r_lcl, &r_ucl),
            values: ranges,
            center: r_bar,
            lcl: r_lcl,
            ucl: r_ucl,
            sigma_hat: cst.d3 * sigma_hat,
        },
    })
}

/// Shewhart $\bar{X}\text{-}S$ control chart on $m \ge 1$ subgroups of size $n \ge 2$
/// (each row of `subgroups` is one subgroup).
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `subgroups.nrows() == 0`,
/// [`SoError::InvalidInput`] if `subgroups.ncols() < 2`, or [`SoError::NonFiniteInput`].
pub fn xbar_s_chart(subgroups: MatRef<'_, f64>) -> SoResult<DualShewhartResult> {
    let m = subgroups.nrows();
    let n = subgroups.ncols();
    if m == 0 {
        return Err(SoError::InsufficientObservations {
            context: "xbar_s_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if n < 2 {
        return Err(SoError::InvalidInput(format!(
            "xbar_s_chart: subgroup size must be >= 2, got {n}"
        )));
    }
    validate_finite_mat("subgroups", subgroups)?;
    let cst = spc_constants(n)?;

    let mut xbars = Vec::with_capacity(m);
    let mut sds = Vec::with_capacity(m);
    let mut row_buf = vec![0.0_f64; n];
    for i in 0..m {
        for (j, slot) in row_buf.iter_mut().enumerate() {
            *slot = subgroups[(i, j)];
        }
        xbars.push(mean(&row_buf)?);
        sds.push(std_dev(&row_buf, 1)?);
    }

    let x_dbar = mean(&xbars)?;
    let s_bar = mean(&sds)?;
    let sigma_hat = s_bar / cst.c4;

    let x_lcl = vec![x_dbar - cst.a3 * s_bar; m];
    let x_ucl = vec![x_dbar + cst.a3 * s_bar; m];
    let s_lcl = vec![cst.b3 * s_bar; m];
    let s_ucl = vec![cst.b4 * s_bar; m];

    Ok(DualShewhartResult {
        primary: ShewhartChartResult {
            out_of_control: find_ooc(&xbars, &x_lcl, &x_ucl),
            values: xbars,
            center: x_dbar,
            lcl: x_lcl,
            ucl: x_ucl,
            sigma_hat,
        },
        dispersion: ShewhartChartResult {
            out_of_control: find_ooc(&sds, &s_lcl, &s_ucl),
            values: sds,
            center: s_bar,
            lcl: s_lcl,
            ucl: s_ucl,
            sigma_hat: sigma_hat * (1.0 - cst.c4 * cst.c4).max(0.0).sqrt(),
        },
    })
}

/// Individuals and Moving Range ($I\text{-}\mathrm{MR}$, span 2) Shewhart chart.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `values.len() < 2`, or
/// [`SoError::NonFiniteInput`] on non-finite values.
pub fn i_mr_chart(values: &[f64]) -> SoResult<DualShewhartResult> {
    if values.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "i_mr_chart".to_owned(),
            required: 2,
            actual: values.len(),
        });
    }
    validate_finite_slice("values", values)?;
    let cst2 = spc_constants(2)?;

    let m = values.len();
    let mr: Vec<f64> = values.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
    let x_bar = mean(values)?;
    let mr_bar = mean(&mr)?;
    let sigma_hat = mr_bar / cst2.d2;

    let i_lcl = vec![x_bar - 3.0 * sigma_hat; m];
    let i_ucl = vec![x_bar + 3.0 * sigma_hat; m];
    let mr_lcl = vec![0.0; m - 1];
    let mr_ucl = vec![cst2.d4_factor * mr_bar; m - 1];

    Ok(DualShewhartResult {
        primary: ShewhartChartResult {
            out_of_control: find_ooc(values, &i_lcl, &i_ucl),
            values: values.to_vec(),
            center: x_bar,
            lcl: i_lcl,
            ucl: i_ucl,
            sigma_hat,
        },
        dispersion: ShewhartChartResult {
            out_of_control: find_ooc(&mr, &mr_lcl, &mr_ucl),
            values: mr,
            center: mr_bar,
            lcl: mr_lcl,
            ucl: mr_ucl,
            sigma_hat: cst2.d3 * sigma_hat,
        },
    })
}

/// Attribute $p$-chart for fraction nonconforming with variable subgroup sizes $n_i \ge 1$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`], or
/// [`SoError::InvalidInput`] if any $n_i = 0$ or $d_i > n_i$.
pub fn p_chart(defects: &[usize], sample_sizes: &[usize]) -> SoResult<ShewhartChartResult> {
    if defects.len() != sample_sizes.len() {
        return Err(SoError::DimensionMismatch {
            context: "p_chart".to_owned(),
            expected: defects.len(),
            actual: sample_sizes.len(),
        });
    }
    if defects.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "p_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let m = defects.len();
    let mut sum_d = 0_u128;
    let mut sum_n = 0_u128;
    let mut props = Vec::with_capacity(m);
    for i in 0..m {
        let d = defects[i];
        let n = sample_sizes[i];
        if n == 0 || d > n {
            return Err(SoError::InvalidInput(format!(
                "p_chart: invalid (defects={d}, sample_size={n}) at index {i}"
            )));
        }
        sum_d += d as u128;
        sum_n += n as u128;
        props.push((d as f64) / (n as f64));
    }
    let p_bar = (sum_d as f64) / (sum_n as f64);
    let mut lcl = Vec::with_capacity(m);
    let mut ucl = Vec::with_capacity(m);
    for &n in sample_sizes {
        let se = ((p_bar * (1.0 - p_bar)) / (n as f64)).max(0.0).sqrt();
        lcl.push((p_bar - 3.0 * se).max(0.0));
        ucl.push((p_bar + 3.0 * se).min(1.0));
    }
    let avg_n = (sum_n as f64) / (m as f64);
    let sigma_hat = ((p_bar * (1.0 - p_bar)) / avg_n).max(0.0).sqrt();

    Ok(ShewhartChartResult {
        out_of_control: find_ooc(&props, &lcl, &ucl),
        values: props,
        center: p_bar,
        lcl,
        ucl,
        sigma_hat,
    })
}

/// Attribute $np$-chart for count of nonconforming units under constant subgroup size `sample_size`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `defects` is empty or
/// [`SoError::InvalidInput`] if `sample_size == 0` or any `defects[i] > sample_size`.
pub fn np_chart(defects: &[usize], sample_size: usize) -> SoResult<ShewhartChartResult> {
    if defects.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "np_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    if sample_size == 0 {
        return Err(SoError::InvalidInput(
            "np_chart: sample_size must be >= 1".to_owned(),
        ));
    }
    let m = defects.len();
    let mut sum_d = 0_u128;
    let mut vals = Vec::with_capacity(m);
    for (i, &d) in defects.iter().enumerate() {
        if d > sample_size {
            return Err(SoError::InvalidInput(format!(
                "np_chart: defects[{i}] ({d}) exceeds sample_size ({sample_size})"
            )));
        }
        sum_d += d as u128;
        vals.push(d as f64);
    }
    let nf = sample_size as f64;
    let p_bar = (sum_d as f64) / ((m as f64) * nf);
    let center = nf * p_bar;
    let sigma_hat = (center * (1.0 - p_bar)).max(0.0).sqrt();
    let lcl = vec![(center - 3.0 * sigma_hat).max(0.0); m];
    let ucl = vec![(center + 3.0 * sigma_hat).min(nf); m];

    Ok(ShewhartChartResult {
        out_of_control: find_ooc(&vals, &lcl, &ucl),
        values: vals,
        center,
        lcl,
        ucl,
        sigma_hat,
    })
}

/// Attribute $c$-chart for count of defects per constant inspection unit.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `counts` is empty.
pub fn c_chart(counts: &[usize]) -> SoResult<ShewhartChartResult> {
    if counts.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "c_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    let m = counts.len();
    let vals: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let c_bar = mean(&vals)?;
    let sigma_hat = c_bar.max(0.0).sqrt();
    let lcl = vec![(c_bar - 3.0 * sigma_hat).max(0.0); m];
    let ucl = vec![c_bar + 3.0 * sigma_hat; m];

    Ok(ShewhartChartResult {
        out_of_control: find_ooc(&vals, &lcl, &ucl),
        values: vals,
        center: c_bar,
        lcl,
        ucl,
        sigma_hat,
    })
}

/// Attribute $u$-chart for defects per unit across variable inspection areas/sizes `units`.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`], [`SoError::InsufficientObservations`],
/// [`SoError::NonFiniteInput`], or [`SoError::InvalidInput`] if any `units[i] <= 0`.
pub fn u_chart(counts: &[usize], units: &[f64]) -> SoResult<ShewhartChartResult> {
    if counts.len() != units.len() {
        return Err(SoError::DimensionMismatch {
            context: "u_chart".to_owned(),
            expected: counts.len(),
            actual: units.len(),
        });
    }
    if counts.is_empty() {
        return Err(SoError::InsufficientObservations {
            context: "u_chart".to_owned(),
            required: 1,
            actual: 0,
        });
    }
    validate_finite_slice("units", units)?;
    let m = counts.len();
    let mut sum_c = NeumaierSum::new();
    let mut sum_a = NeumaierSum::new();
    let mut u_vals = Vec::with_capacity(m);
    for i in 0..m {
        let a = units[i];
        validate_positive("units", a)?;
        let c = counts[i] as f64;
        sum_c.add(c);
        sum_a.add(a);
        u_vals.push(c / a);
    }
    let u_bar = sum_c.sum() / sum_a.sum();
    let mut lcl = Vec::with_capacity(m);
    let mut ucl = Vec::with_capacity(m);
    for &a in units {
        let se = (u_bar / a).max(0.0).sqrt();
        lcl.push((u_bar - 3.0 * se).max(0.0));
        ucl.push(u_bar + 3.0 * se);
    }
    let avg_a = sum_a.sum() / (m as f64);
    let sigma_hat = (u_bar / avg_a).max(0.0).sqrt();

    Ok(ShewhartChartResult {
        out_of_control: find_ooc(&u_vals, &lcl, &ucl),
        values: u_vals,
        center: u_bar,
        lcl,
        ucl,
        sigma_hat,
    })
}

// ============================================================================
// 3. EWMA & Two-Sided Tabular CUSUM Charts
// ============================================================================

/// Exponentially Weighted Moving Average (EWMA) control chart result returned by [`ewma_chart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EwmaChartResult {
    /// EWMA statistics $z_1, \dots, z_n$.
    pub ewma: Vec<f64>,
    /// Target / centerline $\mu_0$.
    pub target: f64,
    /// Process standard deviation $\hat{\sigma}$ used for control limits.
    pub sigma: f64,
    /// Exact time-varying lower control limits $\mathrm{LCL}_t$.
    pub lcl: Vec<f64>,
    /// Exact time-varying upper control limits $\mathrm{UCL}_t$.
    pub ucl: Vec<f64>,
    /// Indices of points violating `ewma[t] < lcl[t]` or `ewma[t] > ucl[t]`.
    pub out_of_control: Vec<usize>,
    /// Smoothing weight $\lambda \in (0, 1\]$.
    pub lambda: f64,
    /// Control-limit width multiplier $L > 0$.
    pub l_factor: f64,
}

/// Exponentially Weighted Moving Average (EWMA) control chart with exact time-varying
/// variance limits (`qcc::ewma` parity).
///
/// When `target` is `None`, estimates $\mu_0 = \bar{x}$. When `sigma` is `None`, estimates
/// $\hat{\sigma} = \overline{\mathrm{MR}} / d_2(2)$ (requiring `values.len() >= 2`).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $\lambda \notin (0, 1\]$, $L \le 0$, or supplied
/// `sigma <= 0`, [`SoError::InsufficientObservations`] if inputs are too short, or
/// [`SoError::NonFiniteInput`].
pub fn ewma_chart(
    values: &[f64],
    lambda: f64,
    l_factor: f64,
    target: Option<f64>,
    sigma: Option<f64>,
) -> SoResult<EwmaChartResult> {
    validate_non_empty("values", values)?;
    validate_finite_slice("values", values)?;
    validate_finite_scalar("lambda", lambda)?;
    if lambda <= 0.0 || lambda > 1.0 {
        return Err(SoError::InvalidInput(format!(
            "ewma_chart: lambda must lie in (0, 1], got {lambda}"
        )));
    }
    validate_positive("l_factor", l_factor)?;

    let mu0 = match target {
        Some(t) => {
            validate_finite_scalar("target", t)?;
            t
        }
        None => mean(values)?,
    };
    let sig = match sigma {
        Some(s) => {
            validate_positive("sigma", s)?;
            s
        }
        None => {
            if values.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "ewma_chart (requires >= 2 points to estimate sigma)".to_owned(),
                    required: 2,
                    actual: values.len(),
                });
            }
            let mr: Vec<f64> = values.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
            let d2_2 = 2.0 / PI.sqrt();
            let est = mean(&mr)? / d2_2;
            if est <= 0.0 {
                return Err(SoError::InvalidInput(
                    "ewma_chart: estimated sigma is zero; supply an explicit positive sigma"
                        .to_owned(),
                ));
            }
            est
        }
    };

    let n = values.len();
    let mut ewma = Vec::with_capacity(n);
    let mut lcl = Vec::with_capacity(n);
    let mut ucl = Vec::with_capacity(n);
    let one_m_lam = 1.0 - lambda;
    let base_var_ratio = lambda / (2.0 - lambda);
    let mut z_prev = mu0;
    let mut pow_2t = 1.0_f64;
    let one_m_lam_sq = one_m_lam * one_m_lam;

    for &x in values {
        let z_t = lambda * x + one_m_lam * z_prev;
        z_prev = z_t;
        pow_2t *= one_m_lam_sq;
        let sigma_zt = sig * (base_var_ratio * (1.0 - pow_2t)).max(0.0).sqrt();
        ewma.push(z_t);
        lcl.push(mu0 - l_factor * sigma_zt);
        ucl.push(mu0 + l_factor * sigma_zt);
    }

    Ok(EwmaChartResult {
        out_of_control: find_ooc(&ewma, &lcl, &ucl),
        ewma,
        target: mu0,
        sigma: sig,
        lcl,
        ucl,
        lambda,
        l_factor,
    })
}

/// Two-sided tabular CUSUM control chart result returned by [`cusum_chart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CusumChartResult {
    /// Upper one-sided cumulative sums $C_t^+ \ge 0$.
    pub c_plus: Vec<f64>,
    /// Lower one-sided cumulative sums $C_t^- \ge 0$.
    pub c_minus: Vec<f64>,
    /// Target mean $\mu_0$.
    pub target: f64,
    /// Process standard deviation $\hat{\sigma}$.
    pub sigma: f64,
    /// Reference slack value $k \ge 0$ (in sigma units, typically `0.5`).
    pub k_slack: f64,
    /// Decision interval $h > 0$ (in sigma units, typically `5.0`).
    pub h_limit: f64,
    /// Indices where $C_t^+ > h$.
    pub upper_alarms: Vec<usize>,
    /// Indices where $C_t^- > h$.
    pub lower_alarms: Vec<usize>,
    /// All out-of-control indices ($C_t^+ > h$ or $C_t^- > h$).
    pub out_of_control: Vec<usize>,
}

/// Two-sided standardized tabular CUSUM control chart (Montgomery / `qcc::cusum` parity).
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `k_slack < 0`, `h_limit <= 0`, or `sigma <= 0`,
/// [`SoError::InsufficientObservations`] if inputs are too short, or [`SoError::NonFiniteInput`].
pub fn cusum_chart(
    values: &[f64],
    k_slack: f64,
    h_limit: f64,
    target: Option<f64>,
    sigma: Option<f64>,
) -> SoResult<CusumChartResult> {
    validate_non_empty("values", values)?;
    validate_finite_slice("values", values)?;
    validate_finite_scalar("k_slack", k_slack)?;
    if k_slack < 0.0 {
        return Err(SoError::InvalidInput(format!(
            "cusum_chart: k_slack must be >= 0, got {k_slack}"
        )));
    }
    validate_positive("h_limit", h_limit)?;

    let mu0 = match target {
        Some(t) => {
            validate_finite_scalar("target", t)?;
            t
        }
        None => mean(values)?,
    };
    let sig = match sigma {
        Some(s) => {
            validate_positive("sigma", s)?;
            s
        }
        None => {
            if values.len() < 2 {
                return Err(SoError::InsufficientObservations {
                    context: "cusum_chart (requires >= 2 points to estimate sigma)".to_owned(),
                    required: 2,
                    actual: values.len(),
                });
            }
            let mr: Vec<f64> = values.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
            let est = mean(&mr)? / (2.0 / PI.sqrt());
            if est <= 0.0 {
                return Err(SoError::InvalidInput(
                    "cusum_chart: estimated sigma is zero; supply an explicit positive sigma"
                        .to_owned(),
                ));
            }
            est
        }
    };

    let n = values.len();
    let mut c_plus = Vec::with_capacity(n);
    let mut c_minus = Vec::with_capacity(n);
    let mut upper_alarms = Vec::new();
    let mut lower_alarms = Vec::new();
    let mut out_of_control = Vec::new();
    let mut cp = 0.0_f64;
    let mut cm = 0.0_f64;

    for (i, &x) in values.iter().enumerate() {
        let u = (x - mu0) / sig;
        cp = (u - k_slack + cp).max(0.0);
        cm = (-u - k_slack + cm).max(0.0);
        c_plus.push(cp);
        c_minus.push(cm);
        let hi = cp > h_limit;
        let lo = cm > h_limit;
        if hi {
            upper_alarms.push(i);
        }
        if lo {
            lower_alarms.push(i);
        }
        if hi || lo {
            out_of_control.push(i);
        }
    }

    Ok(CusumChartResult {
        c_plus,
        c_minus,
        target: mu0,
        sigma: sig,
        k_slack,
        h_limit,
        upper_alarms,
        lower_alarms,
        out_of_control,
    })
}

// ============================================================================
// 4. Multivariate SPC: Hotelling T^2 (Phase I/II) & Lowry-Woodall MEWMA
// ============================================================================

/// SPC monitoring phase governing exact finite-sample Hotelling $T^2$ upper control limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpcPhase {
    /// Phase I retrospective calibration (Tracy–Young–Mason Beta / Phase I $F$ limits).
    #[default]
    PhaseI,
    /// Phase II prospective monitoring of future observations ($F$ prediction limits).
    PhaseII,
}

/// Multivariate Hotelling $T^2$ control chart result returned by [`hotelling_t2_chart`].
#[derive(Debug, Clone, PartialEq)]
pub struct HotellingT2Result {
    /// Hotelling $T^2$ statistic for each monitored subgroup/observation.
    pub t2: Vec<f64>,
    /// Exact upper control limit for the chosen phase and subgroup structure.
    pub ucl: f64,
    /// Indices where `t2[i] > ucl`.
    pub out_of_control: Vec<usize>,
    /// Estimated reference mean vector $\bar{x}$ (or grand mean $\bar{\bar{x}}$).
    pub mean: Vec<f64>,
    /// Estimated reference covariance matrix $S$ (or pooled within-subgroup $S_{\mathrm{pool}}$).
    pub cov: Mat<f64>,
    /// Monitoring phase (`PhaseI` or `PhaseII`).
    pub phase: SpcPhase,
    /// Number of reference subgroups $m$ used in parameter estimation and UCL degrees of freedom.
    pub n_ref_subgroups: usize,
    /// Subgroup size $n \ge 1$.
    pub subgroup_size: usize,
}

/// Subgroup means, grand mean, and sample/pooled covariance matrix.
type MultivarMeanCov = (Vec<Vec<f64>>, Vec<f64>, Mat<f64>);

/// Compute subgroup means and sample/pooled covariance from `mat` (`m * n` rows, `p` cols).
fn estimate_multivar_mean_cov(
    mat: MatRef<'_, f64>,
    subgroup_size: usize,
) -> SoResult<MultivarMeanCov> {
    let n_rows = mat.nrows();
    let p = mat.ncols();
    if !n_rows.is_multiple_of(subgroup_size) {
        return Err(SoError::InvalidInput(format!(
            "hotelling_t2_chart: nrows ({n_rows}) must be a multiple of subgroup_size ({subgroup_size})"
        )));
    }
    let m = n_rows / subgroup_size;
    let inv_n = 1.0 / (subgroup_size as f64);
    let mut sub_means = Vec::with_capacity(m);
    for g in 0..m {
        let mut mu_g = vec![0.0_f64; p];
        for (j, slot) in mu_g.iter_mut().enumerate() {
            let mut acc = NeumaierSum::new();
            for r in 0..subgroup_size {
                acc.add(mat[(g * subgroup_size + r, j)]);
            }
            *slot = acc.sum() * inv_n;
        }
        sub_means.push(mu_g);
    }

    let inv_m = 1.0 / (m as f64);
    let mut grand_mean = vec![0.0_f64; p];
    for (j, slot) in grand_mean.iter_mut().enumerate() {
        let mut acc = NeumaierSum::new();
        for mu_g in &sub_means {
            acc.add(mu_g[j]);
        }
        *slot = acc.sum() * inv_m;
    }

    let mut cov = Mat::<f64>::zeros(p, p);
    if subgroup_size == 1 {
        let denom = (m - 1) as f64;
        for a in 0..p {
            for b in a..p {
                let mut acc = NeumaierSum::new();
                for mu_g in &sub_means {
                    acc.add((mu_g[a] - grand_mean[a]) * (mu_g[b] - grand_mean[b]));
                }
                let val = acc.sum() / denom;
                cov[(a, b)] = val;
                cov[(b, a)] = val;
            }
        }
    } else {
        let denom = (m * (subgroup_size - 1)) as f64;
        for a in 0..p {
            for b in a..p {
                let mut acc = NeumaierSum::new();
                for (g, mu_g) in sub_means.iter().enumerate() {
                    for r in 0..subgroup_size {
                        let row = g * subgroup_size + r;
                        acc.add((mat[(row, a)] - mu_g[a]) * (mat[(row, b)] - mu_g[b]));
                    }
                }
                let val = acc.sum() / denom;
                cov[(a, b)] = val;
                cov[(b, a)] = val;
            }
        }
    }
    symmetrize(&mut cov)?;
    Ok((sub_means, grand_mean, cov))
}

/// Multivariate Hotelling $T^2$ control chart for individuals (`subgroup_size == 1`) or
/// rational subgroups (`subgroup_size >= 2`), supporting exact Phase I and Phase II UCLs.
///
/// Each consecutive block of `subgroup_size` rows in `data` forms one subgroup. When
/// `reference_data` is `Some(ref_mat)`, $\bar{x}$ and $S$ (and reference subgroup count $m$)
/// are estimated from `ref_mat` and applied to monitor `data`; when `None`, they are estimated
/// from `data` itself.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if `subgroup_size == 0`, dimensions do not divide
/// `subgroup_size`, or degrees-of-freedom requirements are violated ($m > p + 1$ for
/// individuals, $m(n - 1) > p$ for subgroups), [`SoError::DimensionMismatch`],
/// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if $S$ is not strictly SPD.
pub fn hotelling_t2_chart(
    data: MatRef<'_, f64>,
    subgroup_size: usize,
    phase: SpcPhase,
    alpha: f64,
    reference_data: Option<MatRef<'_, f64>>,
) -> SoResult<HotellingT2Result> {
    if subgroup_size == 0 {
        return Err(SoError::InvalidInput(
            "hotelling_t2_chart: subgroup_size must be >= 1".to_owned(),
        ));
    }
    validate_alpha("alpha", alpha)?;
    let p = data.ncols();
    if p == 0 || data.nrows() == 0 {
        return Err(SoError::InvalidInput(
            "hotelling_t2_chart: data matrix must be non-empty".to_owned(),
        ));
    }
    validate_finite_mat("data", data)?;

    let ref_mat = match reference_data {
        Some(rm) => {
            if rm.ncols() != p {
                return Err(SoError::DimensionMismatch {
                    context: "hotelling_t2_chart reference_data columns".to_owned(),
                    expected: p,
                    actual: rm.ncols(),
                });
            }
            validate_finite_mat("reference_data", rm)?;
            rm
        }
        None => data,
    };
    if !ref_mat.nrows().is_multiple_of(subgroup_size) {
        return Err(SoError::InvalidInput(format!(
            "hotelling_t2_chart: reference rows ({}) must be a multiple of subgroup_size ({subgroup_size})",
            ref_mat.nrows()
        )));
    }
    let m_ref = ref_mat.nrows() / subgroup_size;
    if subgroup_size == 1 {
        if m_ref <= p + 1 {
            return Err(SoError::InsufficientObservations {
                context: format!(
                    "hotelling_t2_chart individuals (requires m > p + 1 = {})",
                    p + 1
                ),
                required: p + 2,
                actual: m_ref,
            });
        }
    } else if m_ref * (subgroup_size - 1) <= p {
        return Err(SoError::InsufficientObservations {
            context: format!("hotelling_t2_chart subgrouped (requires m*(n-1) > p = {p})"),
            required: p + 1,
            actual: m_ref * (subgroup_size - 1),
        });
    }

    let (ref_means, mean_vec, cov) = estimate_multivar_mean_cov(ref_mat, subgroup_size)?;
    let chol = EquilibratedCholesky::factor_strict(cov.as_ref(), "hotelling_t2_chart")?;

    let mon_means = if reference_data.is_some() {
        if !data.nrows().is_multiple_of(subgroup_size) {
            return Err(SoError::InvalidInput(format!(
                "hotelling_t2_chart: data rows ({}) must be a multiple of subgroup_size ({subgroup_size})",
                data.nrows()
            )));
        }
        let m_mon = data.nrows() / subgroup_size;
        let inv_n = 1.0 / (subgroup_size as f64);
        let mut out = Vec::with_capacity(m_mon);
        for g in 0..m_mon {
            let mut mu_g = vec![0.0_f64; p];
            for (j, slot) in mu_g.iter_mut().enumerate() {
                let mut acc = NeumaierSum::new();
                for r in 0..subgroup_size {
                    acc.add(data[(g * subgroup_size + r, j)]);
                }
                *slot = acc.sum() * inv_n;
            }
            out.push(mu_g);
        }
        out
    } else {
        ref_means
    };

    let nf = subgroup_size as f64;
    let mut t2 = Vec::with_capacity(mon_means.len());
    let mut diff = vec![0.0_f64; p];
    for mu_g in &mon_means {
        for j in 0..p {
            diff[j] = mu_g[j] - mean_vec[j];
        }
        chol.solve_lower_in_place(&mut diff)?;
        let mut sq = NeumaierSum::new();
        for &v in &diff {
            sq.add(v * v);
        }
        t2.push(nf * sq.sum());
    }

    let mf = m_ref as f64;
    let pf = p as f64;
    let ucl = if subgroup_size == 1 {
        match phase {
            SpcPhase::PhaseI => {
                let b_dist = Beta::new(0.5 * pf, 0.5 * (mf - pf - 1.0))?;
                (((mf - 1.0) * (mf - 1.0)) / mf) * b_dist.isf(alpha)
            }
            SpcPhase::PhaseII => {
                let f_dist = FisherF::new(pf, mf - pf)?;
                ((pf * (mf + 1.0) * (mf - 1.0)) / (mf * (mf - pf))) * f_dist.isf(alpha)
            }
        }
    } else {
        let df2 = mf * nf - mf - pf + 1.0;
        let f_dist = FisherF::new(pf, df2)?;
        match phase {
            SpcPhase::PhaseI => ((pf * (mf - 1.0) * (nf - 1.0)) / df2) * f_dist.isf(alpha),
            SpcPhase::PhaseII => ((pf * (mf + 1.0) * (nf - 1.0)) / df2) * f_dist.isf(alpha),
        }
    };

    let out_of_control: Vec<usize> = t2
        .iter()
        .enumerate()
        .filter_map(|(i, &val)| (val > ucl).then_some(i))
        .collect();

    Ok(HotellingT2Result {
        t2,
        ucl,
        out_of_control,
        mean: mean_vec,
        cov,
        phase,
        n_ref_subgroups: m_ref,
        subgroup_size,
    })
}

/// Multivariate EWMA (Lowry–Woodall 1992) control chart result returned by [`mewma_chart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MewmaChartResult {
    /// MEWMA quadratic-form statistics $T_t^2$.
    pub t2: Vec<f64>,
    /// Upper control limit $h$ (user-supplied or asymptotic $\chi^2_{p, 1-\alpha}$).
    pub ucl: f64,
    /// Indices where `t2[t] > ucl`.
    pub out_of_control: Vec<usize>,
    /// Smoothing weight $r \in (0, 1\]$.
    pub r: f64,
}

/// Lowry–Woodall (1992) Multivariate EWMA (MEWMA) control chart using a single strict
/// Cholesky factorization of $\Sigma_0$.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if $r \notin (0, 1\]$, `data` is empty, or `h_limit <= 0`,
/// [`SoError::DimensionMismatch`] if `mu_0` or `sigma_0` dimensions mismatch `data.ncols()`,
/// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if `sigma_0` is not SPD.
pub fn mewma_chart(
    data: MatRef<'_, f64>,
    r: f64,
    mu_0: &[f64],
    sigma_0: MatRef<'_, f64>,
    h_limit: Option<f64>,
    alpha: f64,
) -> SoResult<MewmaChartResult> {
    let n = data.nrows();
    let p = data.ncols();
    if n == 0 || p == 0 {
        return Err(SoError::InvalidInput(
            "mewma_chart: data matrix must be non-empty".to_owned(),
        ));
    }
    validate_finite_mat("data", data)?;
    validate_finite_scalar("r", r)?;
    if r <= 0.0 || r > 1.0 {
        return Err(SoError::InvalidInput(format!(
            "mewma_chart: smoothing parameter r must lie in (0, 1], got {r}"
        )));
    }
    if mu_0.len() != p {
        return Err(SoError::DimensionMismatch {
            context: "mewma_chart mu_0".to_owned(),
            expected: p,
            actual: mu_0.len(),
        });
    }
    validate_finite_slice("mu_0", mu_0)?;
    if sigma_0.nrows() != p || sigma_0.ncols() != p {
        return Err(SoError::DimensionMismatch {
            context: "mewma_chart sigma_0".to_owned(),
            expected: p,
            actual: sigma_0.nrows(),
        });
    }
    validate_finite_mat("sigma_0", sigma_0)?;
    validate_alpha("alpha", alpha)?;

    let ucl = match h_limit {
        Some(h) => {
            validate_positive("h_limit", h)?;
            h
        }
        None => ChiSquared::new(p as f64)?.isf(alpha),
    };

    let chol = EquilibratedCholesky::factor_strict(sigma_0, "mewma_chart sigma_0")?;
    let mut z = vec![0.0_f64; p];
    let mut work = vec![0.0_f64; p];
    let mut t2 = Vec::with_capacity(n);
    let one_m_r = 1.0 - r;
    let one_m_r_sq = one_m_r * one_m_r;
    let mut pow_2t = 1.0_f64;

    for i in 0..n {
        for j in 0..p {
            z[j] = r * (data[(i, j)] - mu_0[j]) + one_m_r * z[j];
        }
        pow_2t *= one_m_r_sq;
        work.copy_from_slice(&z);
        chol.solve_lower_in_place(&mut work)?;
        let mut sq = NeumaierSum::new();
        for &v in &work {
            sq.add(v * v);
        }
        let scale = (2.0 - r) / (r * (1.0 - pow_2t));
        t2.push(scale * sq.sum());
    }

    let out_of_control: Vec<usize> = t2
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v > ucl).then_some(i))
        .collect();

    Ok(MewmaChartResult {
        t2,
        ucl,
        out_of_control,
        r,
    })
}

// ============================================================================
// 5. Process Capability Indices with Exact Chi-Square, Bissell & NCT CIs
// ============================================================================

/// Process capability summary returned by [`process_capability`].
///
/// `cpk_ci_exact_nct` reports the Chou–Owen–Borrego (1990) one-sided noncentral-$t$ plug-in
/// confidence interval evaluated at $\hat{C}_{pk} = \min(\hat{C}_{pl}, \hat{C}_{pu})$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityResult {
    /// Sample mean $\bar{x}$.
    pub mean: f64,
    /// Within-subgroup standard deviation $\hat{\sigma}_W$.
    pub sigma_within: f64,
    /// Overall sample standard deviation $\hat{\sigma}_O$ (`ddof = 1`).
    pub sigma_overall: f64,
    /// Degrees of freedom $\nu_W$ associated with $\hat{\sigma}_W$.
    pub df_within: f64,
    /// Degrees of freedom $\nu_O = N - 1$ associated with $\hat{\sigma}_O$.
    pub df_overall: f64,
    /// Short-term potential capability $C_p = (\mathrm{USL} - \mathrm{LSL}) / (6\hat{\sigma}_W)$.
    pub cp: f64,
    /// Lower capability index $C_{pl} = (\bar{x} - \mathrm{LSL}) / (3\hat{\sigma}_W)$.
    pub cpl: f64,
    /// Upper capability index $C_{pu} = (\mathrm{USL} - \bar{x}) / (3\hat{\sigma}_W)$.
    pub cpu: f64,
    /// Actual capability index $C_{pk} = \min(C_{pl}, C_{pu})$.
    pub cpk: f64,
    /// Taguchi capability index $C_{pm}$ (when `target` is supplied).
    pub cpm: Option<f64>,
    /// Overall potential performance $P_p = (\mathrm{USL} - \mathrm{LSL}) / (6\hat{\sigma}_O)$.
    pub pp: f64,
    /// Overall lower performance $P_{pl}$.
    pub ppl: f64,
    /// Overall upper performance $P_{pu}$.
    pub ppu: f64,
    /// Overall actual performance $P_{pk} = \min(P_{pl}, P_{pu})$.
    pub ppk: f64,
    /// Exact $\chi^2_{\nu_W}$ confidence interval for $C_p$.
    pub cp_ci: ConfInt,
    /// Exact $\chi^2_{\nu_O}$ confidence interval for $P_p$.
    pub pp_ci: ConfInt,
    /// Bissell asymptotic normal confidence interval for $C_{pk}$ (`qcc::process.capability`).
    pub cpk_ci_bissell: ConfInt,
    /// Exact noncentral-$t$ confidence interval for $C_{pl}$.
    pub cpl_ci_nct: ConfInt,
    /// Exact noncentral-$t$ confidence interval for $C_{pu}$.
    pub cpu_ci_nct: ConfInt,
    /// Chou–Owen–Borrego one-sided noncentral-$t$ plug-in confidence interval for $C_{pk}$.
    pub cpk_ci_exact_nct: ConfInt,
    /// Bissell asymptotic normal confidence interval for $P_{pk}$.
    pub ppk_ci_bissell: ConfInt,
}

/// Invert strictly decreasing $\delta \mapsto \operatorname{nct\_cdf}(t_{\mathrm{obs}}, \nu, \delta)$
/// with exponentially expanded brackets around the Bissell interval before `brent_root`.
fn invert_nct_ncp(t_obs: f64, df: f64, target_prob: f64, init_half_width: f64) -> SoResult<f64> {
    let mut lo = t_obs - init_half_width;
    let mut hi = t_obs + init_half_width;

    let mut step_lo = init_half_width;
    for _ in 0..60 {
        if nct_cdf(t_obs, df, lo) > target_prob {
            break;
        }
        lo -= step_lo;
        step_lo *= 2.0;
    }

    let mut step_hi = init_half_width;
    for _ in 0..60 {
        if nct_cdf(t_obs, df, hi) < target_prob {
            break;
        }
        hi += step_hi;
        step_hi *= 2.0;
    }

    brent_root(
        |delta| nct_cdf(t_obs, df, delta) - target_prob,
        lo,
        hi,
        1e-12,
        200,
    )
}

/// Exact one-sided noncentral-$t$ confidence interval for a capability index $\hat{C}$
/// ($C_{pl}$, $C_{pu}$, or Chou–Owen–Borrego plug-in for $C_{pk}$).
fn capability_nct_ci(c_hat: f64, n: usize, df: f64, alpha: f64) -> SoResult<ConfInt> {
    let nf = n as f64;
    let scale = 3.0 * nf.sqrt();
    let t_obs = scale * c_hat;
    let se_bissell = (1.0 / (9.0 * nf) + (c_hat * c_hat) / (2.0 * df)).sqrt();
    let init_hw = (12.0 * nf.sqrt() * se_bissell).max(1.0);

    let delta_lo = invert_nct_ncp(t_obs, df, 1.0 - 0.5 * alpha, init_hw)?;
    let delta_hi = invert_nct_ncp(t_obs, df, 0.5 * alpha, init_hw)?;
    let lo = (delta_lo / scale).min(delta_hi / scale);
    let hi = (delta_lo / scale).max(delta_hi / scale);
    ConfInt::new(lo, hi, 1.0 - alpha)
}

/// Compute process capability indices ($C_p, C_{pl}, C_{pu}, C_{pk}, C_{pm}, P_p, P_{pk}$)
/// together with exact $\chi^2$, Bissell, and Chou–Owen–Borrego noncentral-$t$ confidence intervals.
///
/// If `sigma_within` is `Some((sigma_w, df_w))`, uses that short-term estimate and degrees of
/// freedom for $C$-indices; otherwise sets `sigma_within = sigma_overall` and `df_within = N - 1`.
///
/// # Errors
///
/// Returns [`SoError::InsufficientObservations`] if `data.len() < 2`,
/// [`SoError::NonFiniteInput`] on non-finite inputs, or [`SoError::InvalidInput`] if
/// `lsl >= usl`, sample variance is zero, supplied `sigma_within` / `df_within` are non-positive,
/// or `alpha` is outside `(0, 1)`.
pub fn process_capability(
    data: &[f64],
    lsl: f64,
    usl: f64,
    target: Option<f64>,
    sigma_within: Option<(f64, f64)>,
    alpha: f64,
) -> SoResult<CapabilityResult> {
    if data.len() < 2 {
        return Err(SoError::InsufficientObservations {
            context: "process_capability".to_owned(),
            required: 2,
            actual: data.len(),
        });
    }
    validate_finite_slice("data", data)?;
    validate_finite_scalar("lsl", lsl)?;
    validate_finite_scalar("usl", usl)?;
    if lsl >= usl {
        return Err(SoError::InvalidInput(format!(
            "process_capability: requires lsl < usl, got lsl={lsl}, usl={usl}"
        )));
    }
    validate_alpha("alpha", alpha)?;
    if let Some(t) = target {
        validate_finite_scalar("target", t)?;
    }

    let n = data.len();
    let nf = n as f64;
    let x_bar = mean(data)?;
    let sigma_o = std_dev(data, 1)?;
    if sigma_o <= 0.0 {
        return Err(SoError::InvalidInput(
            "process_capability: sample standard deviation must be strictly positive".to_owned(),
        ));
    }
    let df_o = (n - 1) as f64;

    let (sigma_w, df_w) = match sigma_within {
        Some((sw, dfw)) => {
            validate_positive("sigma_within", sw)?;
            validate_positive("df_within", dfw)?;
            (sw, dfw)
        }
        None => (sigma_o, df_o),
    };

    let span = usl - lsl;
    let cp = span / (6.0 * sigma_w);
    let cpl = (x_bar - lsl) / (3.0 * sigma_w);
    let cpu = (usl - x_bar) / (3.0 * sigma_w);
    let cpk = cpl.min(cpu);
    let cpm = target.map(|t| {
        let d = x_bar - t;
        span / (6.0 * (sigma_w * sigma_w + d * d).sqrt())
    });

    let pp = span / (6.0 * sigma_o);
    let ppl = (x_bar - lsl) / (3.0 * sigma_o);
    let ppu = (usl - x_bar) / (3.0 * sigma_o);
    let ppk = ppl.min(ppu);

    let chi_w = ChiSquared::new(df_w)?;
    let cp_ci = ConfInt::new(
        cp * (chi_w.ppf(0.5 * alpha) / df_w).sqrt(),
        cp * (chi_w.ppf(1.0 - 0.5 * alpha) / df_w).sqrt(),
        1.0 - alpha,
    )?;

    let chi_o = ChiSquared::new(df_o)?;
    let pp_ci = ConfInt::new(
        pp * (chi_o.ppf(0.5 * alpha) / df_o).sqrt(),
        pp * (chi_o.ppf(1.0 - 0.5 * alpha) / df_o).sqrt(),
        1.0 - alpha,
    )?;

    let z_crit = norm_ppf(1.0 - 0.5 * alpha);
    let se_cpk = (1.0 / (9.0 * nf) + (cpk * cpk) / (2.0 * df_w)).sqrt();
    let cpk_ci_bissell = ConfInt::new(cpk - z_crit * se_cpk, cpk + z_crit * se_cpk, 1.0 - alpha)?;

    let se_ppk = (1.0 / (9.0 * nf) + (ppk * ppk) / (2.0 * df_o)).sqrt();
    let ppk_ci_bissell = ConfInt::new(ppk - z_crit * se_ppk, ppk + z_crit * se_ppk, 1.0 - alpha)?;

    let cpl_ci_nct = capability_nct_ci(cpl, n, df_w, alpha)?;
    let cpu_ci_nct = capability_nct_ci(cpu, n, df_w, alpha)?;
    let cpk_ci_exact_nct = capability_nct_ci(cpk, n, df_w, alpha)?;

    Ok(CapabilityResult {
        mean: x_bar,
        sigma_within: sigma_w,
        sigma_overall: sigma_o,
        df_within: df_w,
        df_overall: df_o,
        cp,
        cpl,
        cpu,
        cpk,
        cpm,
        pp,
        ppl,
        ppu,
        ppk,
        cp_ci,
        pp_ci,
        cpk_ci_bissell,
        cpl_ci_nct,
        cpu_ci_nct,
        cpk_ci_exact_nct,
        ppk_ci_bissell,
    })
}

// ============================================================================
// 6. Balanced Two-Way Crossed ANOVA Gage R&R (AIAG MSA 4th Ed.)
// ============================================================================

/// Balanced two-way crossed ANOVA Gage R&R result returned by [`gage_rr_anova`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GageRrResult {
    /// Number of parts $p \ge 2$.
    pub n_parts: usize,
    /// Number of operators $o \ge 2$.
    pub n_operators: usize,
    /// Number of replicates per part-operator cell $r \ge 2$.
    pub n_replicates: usize,
    /// Part sum of squares $\mathrm{SS}_P$.
    pub ss_part: f64,
    /// Operator sum of squares $\mathrm{SS}_O$.
    pub ss_operator: f64,
    /// Part-by-operator interaction sum of squares $\mathrm{SS}_{PO}$.
    pub ss_interaction: f64,
    /// Pure repeatability (within-cell error) sum of squares $\mathrm{SS}_E$.
    pub ss_repeatability: f64,
    /// Part mean square $\mathrm{MS}_P$.
    pub ms_part: f64,
    /// Operator mean square $\mathrm{MS}_O$.
    pub ms_operator: f64,
    /// Interaction mean square $\mathrm{MS}_{PO}$.
    pub ms_interaction: f64,
    /// Repeatability mean square $\mathrm{MS}_E$.
    pub ms_repeatability: f64,
    /// Interaction $F$-statistic $\mathrm{MS}_{PO} / \mathrm{MS}_E$.
    pub f_interaction: f64,
    /// Upper-tail $F$-test $p$-value for part-by-operator interaction.
    pub p_interaction: f64,
    /// Whether the interaction term was pooled into repeatability ($p_{PO} > \alpha_{\mathrm{int}}$).
    pub interaction_pooled: bool,
    /// Repeatability variance component $\hat{\sigma}_{\mathrm{Repeat}}^2$.
    pub var_repeatability: f64,
    /// Operator variance component $\hat{\sigma}_{\mathrm{Op}}^2$.
    pub var_operator: f64,
    /// Part-by-operator interaction variance component $\hat{\sigma}_{PO}^2$ (`0.0` if pooled).
    pub var_interaction: f64,
    /// Reproducibility variance component $\hat{\sigma}_{\mathrm{Reprod}}^2 = \hat{\sigma}_{\mathrm{Op}}^2 + \hat{\sigma}_{PO}^2$.
    pub var_reproducibility: f64,
    /// Total Gage R&R variance $\hat{\sigma}_{\mathrm{GRR}}^2 = \hat{\sigma}_{\mathrm{Repeat}}^2 + \hat{\sigma}_{\mathrm{Reprod}}^2$.
    pub var_grr: f64,
    /// Part-to-part variance component $\hat{\sigma}_{\mathrm{Part}}^2$.
    pub var_part: f64,
    /// Total study variance $\hat{\sigma}_{\mathrm{Total}}^2 = \hat{\sigma}_{\mathrm{GRR}}^2 + \hat{\sigma}_{\mathrm{Part}}^2$.
    pub var_total: f64,
    /// Percent Gage R&R of total study variation $100\,\hat{\sigma}_{\mathrm{GRR}} / \hat{\sigma}_{\mathrm{Total}}$.
    pub pct_grr: f64,
    /// Percent Gage R&R variance contribution $100\,\hat{\sigma}_{\mathrm{GRR}}^2 / \hat{\sigma}_{\mathrm{Total}}^2$.
    pub pct_contribution: f64,
    /// AIAG number of distinct categories $\mathrm{ndc} = \max(1, \lfloor \sqrt{2}\,\hat{\sigma}_{\mathrm{Part}} / \hat{\sigma}_{\mathrm{GRR}} \rfloor)$.
    pub ndc: usize,
}

/// Balanced two-way crossed random-effects ANOVA Gage R&R study (AIAG MSA 4th edition).
///
/// `measurements` is a flat slice of length `n_parts * n_operators * n_replicates` indexed
/// in C-order as `((part * n_operators) + operator) * n_replicates + replicate`.
/// When `alpha_interaction` is `Some(a)` (AIAG default `0.25`) and $p_{PO} > a$, the
/// interaction term is pooled into repeatability.
///
/// # Errors
///
/// Returns [`SoError::InvalidInput`] if any factor dimension is $< 2$ or `alpha_interaction`
/// is outside `(0, 1)`, [`SoError::DimensionMismatch`] if `measurements.len() != p * o * r`,
/// or [`SoError::NonFiniteInput`] on non-finite entries.
pub fn gage_rr_anova(
    measurements: &[f64],
    n_parts: usize,
    n_operators: usize,
    n_replicates: usize,
    alpha_interaction: Option<f64>,
) -> SoResult<GageRrResult> {
    if n_parts < 2 || n_operators < 2 || n_replicates < 2 {
        return Err(SoError::InvalidInput(format!(
            "gage_rr_anova: requires n_parts >= 2, n_operators >= 2, n_replicates >= 2, got ({n_parts}, {n_operators}, {n_replicates})"
        )));
    }
    if let Some(a) = alpha_interaction {
        validate_alpha("alpha_interaction", a)?;
    }
    let expected = n_parts
        .checked_mul(n_operators)
        .and_then(|v| v.checked_mul(n_replicates))
        .ok_or_else(|| {
            SoError::InvalidInput("gage_rr_anova: dimension product overflow".to_owned())
        })?;
    if measurements.len() != expected {
        return Err(SoError::DimensionMismatch {
            context: "gage_rr_anova measurements".to_owned(),
            expected,
            actual: measurements.len(),
        });
    }
    validate_finite_slice("measurements", measurements)?;

    let grand = mean(measurements)?;
    let pf = n_parts as f64;
    let of = n_operators as f64;
    let rf = n_replicates as f64;

    let mut part_means = vec![0.0_f64; n_parts];
    let mut op_means = vec![0.0_f64; n_operators];
    let mut cell_means = vec![0.0_f64; n_parts * n_operators];

    for p in 0..n_parts {
        let mut p_acc = NeumaierSum::new();
        for o in 0..n_operators {
            let mut c_acc = NeumaierSum::new();
            let base = (p * n_operators + o) * n_replicates;
            for r in 0..n_replicates {
                let d = measurements[base + r] - grand;
                c_acc.add(d);
            }
            let c_mean = c_acc.sum() / rf;
            cell_means[p * n_operators + o] = c_mean;
            p_acc.add(c_mean);
        }
        part_means[p] = p_acc.sum() / of;
    }
    for (o, op_m) in op_means.iter_mut().enumerate() {
        let mut o_acc = NeumaierSum::new();
        for p in 0..n_parts {
            o_acc.add(cell_means[p * n_operators + o]);
        }
        *op_m = o_acc.sum() / pf;
    }

    let mut ss_p_acc = NeumaierSum::new();
    for &pm in &part_means {
        ss_p_acc.add(pm * pm);
    }
    let ss_part = of * rf * ss_p_acc.sum();

    let mut ss_o_acc = NeumaierSum::new();
    for &om in &op_means {
        ss_o_acc.add(om * om);
    }
    let ss_operator = pf * rf * ss_o_acc.sum();

    let mut ss_po_acc = NeumaierSum::new();
    let mut ss_e_acc = NeumaierSum::new();
    for p in 0..n_parts {
        for o in 0..n_operators {
            let cm = cell_means[p * n_operators + o];
            let inter = cm - part_means[p] - op_means[o];
            ss_po_acc.add(inter * inter);
            let base = (p * n_operators + o) * n_replicates;
            for r in 0..n_replicates {
                let d = (measurements[base + r] - grand) - cm;
                ss_e_acc.add(d * d);
            }
        }
    }
    let ss_interaction = rf * ss_po_acc.sum();
    let ss_repeatability = ss_e_acc.sum();

    let df_p = (n_parts - 1) as f64;
    let df_o = (n_operators - 1) as f64;
    let df_po = df_p * df_o;
    let df_e = pf * of * (rf - 1.0);

    let ms_part = ss_part / df_p;
    let ms_operator = ss_operator / df_o;
    let ms_interaction = ss_interaction / df_po;
    let ms_repeatability = ss_repeatability / df_e;

    let (f_interaction, p_interaction) = if ms_repeatability > 0.0 {
        let f_val = ms_interaction / ms_repeatability;
        let p_val = FisherF::new(df_po, df_e)?.sf(f_val).clamp(0.0, 1.0);
        (f_val, p_val)
    } else if ms_interaction == 0.0 {
        (0.0, 1.0)
    } else {
        (f64::INFINITY, 0.0)
    };

    let interaction_pooled = alpha_interaction.is_some_and(|a| p_interaction > a);

    let (var_repeatability, var_interaction, var_operator, var_part) = if interaction_pooled {
        let ms_pool = (ss_repeatability + ss_interaction) / (df_e + df_po);
        (
            ms_pool.max(0.0),
            0.0,
            ((ms_operator - ms_pool) / (pf * rf)).max(0.0),
            ((ms_part - ms_pool) / (of * rf)).max(0.0),
        )
    } else {
        (
            ms_repeatability.max(0.0),
            ((ms_interaction - ms_repeatability) / rf).max(0.0),
            ((ms_operator - ms_interaction) / (pf * rf)).max(0.0),
            ((ms_part - ms_interaction) / (of * rf)).max(0.0),
        )
    };

    let var_reproducibility = var_operator + var_interaction;
    let var_grr = var_repeatability + var_reproducibility;
    let var_total = var_grr + var_part;

    let (pct_grr, pct_contribution) = if var_total > 0.0 {
        (
            100.0 * (var_grr / var_total).sqrt(),
            100.0 * (var_grr / var_total),
        )
    } else {
        (0.0, 0.0)
    };

    let ndc = if var_grr > 0.0 {
        let raw = (SQRT_2 * (var_part / var_grr).sqrt()).floor();
        if raw.is_finite() && raw >= 1.0 {
            (raw as usize).max(1)
        } else {
            1
        }
    } else if var_part > 0.0 {
        usize::MAX
    } else {
        1
    };

    Ok(GageRrResult {
        n_parts,
        n_operators,
        n_replicates,
        ss_part,
        ss_operator,
        ss_interaction,
        ss_repeatability,
        ms_part,
        ms_operator,
        ms_interaction,
        ms_repeatability,
        f_interaction,
        p_interaction,
        interaction_pooled,
        var_repeatability,
        var_operator,
        var_interaction,
        var_reproducibility,
        var_grr,
        var_part,
        var_total,
        pct_grr,
        pct_contribution,
        ndc,
    })
}
