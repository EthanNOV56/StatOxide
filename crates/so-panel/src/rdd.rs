//! Regression Discontinuity Design (`rdrobust` & `rddensity` parity):
//! - [`RddModel`]: Sharp and Fuzzy RDD with Triangular / Epanechnikov / Uniform kernels,
//!   local linear ($p = 1$) and local quadratic ($p = 2$) polynomial regressions, automatic
//!   MSE-optimal CCT / Imbens–Kalyanaraman bandwidth selection, and exact Calonico–Cattaneo–Titiunik
//!   (2014) robust bias-corrected inference (conventional $\hat{\tau}$, bias-corrected
//!   $\hat{\tau}_{\text{bc}}$, conventional SE, CCT robust SE, and robust CI).
//! - [`rdd_density_test`]: Cattaneo–Jansson–Ma (2020) local polynomial CDF-based density
//!   discontinuity manipulation test requiring zero pre-binning.

use serde::{Deserialize, Serialize};
use so_core::{
    Alternative, ConfInt, HypothesisTest, SoError, SoResult, SummaryTable, validate_finite_slice,
    validate_positive,
};
use so_dist::{ContinuousDist, Normal};
use so_linalg::{
    ColPivQrSolver, L2NormAccumulator, Mat, col_ref_from_slice, col_to_vec, dot, l2_norm,
    mat_vec_mul, pow2_exponent, scale_by_pow2_exp, sterbenz_anchor, weighted_l2_norm,
};

use crate::utils::{
    CoefTableInput, build_summary_table, exact_pow2_scale, invert_symmetric, normal_two_sided_p,
    quad_form, quantile_type7, symmetrize, validate_alpha,
};

// ============================================================================
// 1. Kernel Functions & Exact Analytic Moment Constants
// ============================================================================

/// Boundary kernel function for local polynomial Regression Discontinuity estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RddKernel {
    /// Triangular (edge) kernel $K(u) = (1 - |u|)_+$ (MSE-optimal boundary kernel; default).
    #[default]
    Triangular,
    /// Epanechnikov kernel $K(u) = \frac{3}{4}(1 - u^2)_+$.
    Epanechnikov,
    /// Uniform (rectangular) kernel $K(u) = \frac{1}{2}\mathbb{1}(|u| \le 1)$.
    Uniform,
}

impl RddKernel {
    /// Evaluate $K(u)$ at normalized distance $u \in \mathbb{R}$.
    #[must_use]
    pub fn eval(self, u: f64) -> f64 {
        let au = u.abs();
        if au >= 1.0 {
            return 0.0;
        }
        match self {
            Self::Triangular => 1.0 - au,
            Self::Epanechnikov => 0.75 * (1.0 - au * au),
            Self::Uniform => 0.5,
        }
    }

    /// Exact one-sided kernel moment $\nu_k = \int_0^1 u^k K(u)\,du$.
    fn nu(self, k: usize) -> f64 {
        let kf = k as f64;
        match self {
            Self::Triangular => 1.0 / ((kf + 1.0) * (kf + 2.0)),
            Self::Epanechnikov => 1.5 / ((kf + 1.0) * (kf + 3.0)),
            Self::Uniform => 0.5 / (kf + 1.0),
        }
    }

    /// Exact one-sided squared-kernel moment $\psi_k = \int_0^1 u^k K(u)^2\,du$.
    fn psi(self, k: usize) -> f64 {
        let kf = k as f64;
        match self {
            Self::Triangular => 2.0 / ((kf + 1.0) * (kf + 2.0) * (kf + 3.0)),
            Self::Epanechnikov => 4.5 / ((kf + 1.0) * (kf + 3.0) * (kf + 5.0)),
            Self::Uniform => 0.25 / (kf + 1.0),
        }
    }

    /// Exact asymptotic boundary bias constant $B_{p,K} = e_0^\top \Gamma_p^{-1} \Lambda_p$
    /// and variance constant $V_{p,K} = e_0^\top \Gamma_p^{-1} \Psi_p \Gamma_p^{-1} e_0$.
    fn mse_constants(self, p: usize) -> SoResult<(f64, f64)> {
        let d = p + 1;
        let gamma = Mat::from_fn(d, d, |i, j| self.nu(i + j));
        let psi_mat = Mat::from_fn(d, d, |i, j| self.psi(i + j));
        let lambda: Vec<f64> = (0..d).map(|i| self.nu(p + 1 + i)).collect();

        let gamma_inv = invert_symmetric(gamma.as_ref())?;
        let g_inv_lam = mat_vec_mul(gamma_inv.as_ref(), &lambda)?;
        let bias_const = g_inv_lam[0];

        let e0_gamma_inv: Vec<f64> = (0..d).map(|i| gamma_inv[(i, 0)]).collect();
        let var_const = quad_form(&e0_gamma_inv, psi_mat.as_ref())?.max(1e-12);
        Ok((bias_const, var_const))
    }
}

// ============================================================================
// 2. Sharp & Fuzzy RDD with CCT (2014) Robust Bias-Corrected Inference
// ============================================================================

/// Configuration for [`RddModel`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RddConfig {
    /// Boundary kernel function (`Triangular`, `Epanechnikov`, or `Uniform`).
    pub kernel: RddKernel,
    /// Local polynomial order $p$ for the main estimator (`1` = local linear, `2` = local quadratic; default `1`).
    pub poly_order: usize,
    /// Local polynomial order $q$ for bias estimation (`None` uses `poly_order + 1`).
    pub bias_poly_order: Option<usize>,
    /// Optional explicit main bandwidth $h > 0$ (`None` uses MSE-optimal CCT / IK selector).
    pub bandwidth: Option<f64>,
    /// Optional explicit bias-estimation bandwidth $b > 0$ (`None` selects automatically).
    pub bias_bandwidth: Option<f64>,
    /// Number of same-side nearest neighbors for CCT (2014) heteroskedastic variance estimation
    /// (default `3`; set `0` to use HC2 local polynomial residuals).
    pub nn_matches: usize,
    /// Significance level for conventional and CCT robust confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for RddConfig {
    fn default() -> Self {
        Self {
            kernel: RddKernel::Triangular,
            poly_order: 1,
            bias_poly_order: None,
            bandwidth: None,
            bias_bandwidth: None,
            nn_matches: 3,
            alpha: 0.05,
        }
    }
}

impl RddConfig {
    fn validate(&self) -> SoResult<usize> {
        validate_alpha(self.alpha)?;
        if self.poly_order == 0 || self.poly_order > 3 {
            return Err(SoError::InvalidInput(format!(
                "RddConfig::poly_order must be in 1..=3, got {}",
                self.poly_order
            )));
        }
        let q = self.bias_poly_order.unwrap_or(self.poly_order + 1);
        if q <= self.poly_order || q > 4 {
            return Err(SoError::InvalidInput(format!(
                "RddConfig::bias_poly_order must satisfy poly_order < q <= 4, got p={}, q={q}",
                self.poly_order
            )));
        }
        if let Some(h) = self.bandwidth {
            validate_positive("RddConfig::bandwidth", h)?;
        }
        if let Some(b) = self.bias_bandwidth {
            validate_positive("RddConfig::bias_bandwidth", b)?;
        }
        Ok(q)
    }
}

/// Fitted Sharp or Fuzzy Regression Discontinuity result returned by [`RddModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RddFit {
    /// `true` for Fuzzy RDD (local 2SLS), `false` for Sharp RDD.
    pub is_fuzzy: bool,
    /// Conventional local polynomial RD estimate $\hat{\tau}_{\text{conv}}$.
    pub tau_conventional: f64,
    /// Conventional standard error $\widehat{\mathrm{SE}}_{\text{conv}}$.
    pub se_conventional: f64,
    /// Conventional $z$-statistic.
    pub z_conventional: f64,
    /// Conventional two-sided $p$-value.
    pub p_conventional: f64,
    /// Conventional $(1 - \alpha)$ confidence interval.
    pub ci_conventional: ConfInt,
    /// CCT (2014) bias-corrected RD estimate $\hat{\tau}_{\text{bc}}$.
    pub tau_bias_corrected: f64,
    /// Estimated leading finite-sample bias $\hat{\tau}_{\text{conv}} - \hat{\tau}_{\text{bc}}$.
    pub bias_estimate: f64,
    /// CCT (2014) robust standard error incorporating bias-estimation uncertainty.
    pub se_robust: f64,
    /// CCT (2014) robust bias-corrected $z$-statistic $\hat{\tau}_{\text{bc}} / \widehat{\mathrm{SE}}_{\text{robust}}$.
    pub z_robust: f64,
    /// CCT (2014) robust two-sided $p$-value.
    pub p_robust: f64,
    /// CCT (2014) robust $(1 - \alpha)$ confidence interval centered at $\hat{\tau}_{\text{bc}}$.
    pub ci_robust: ConfInt,
    /// Main local polynomial bandwidth $h$.
    pub bandwidth: f64,
    /// Pilot bias-estimation bandwidth $b$.
    pub bias_bandwidth: f64,
    /// Discontinuity cutoff $c$.
    pub cutoff: f64,
    /// Main polynomial order $p$.
    pub poly_order: usize,
    /// Bias polynomial order $q$.
    pub bias_poly_order: usize,
    /// Boundary kernel function used.
    pub kernel: RddKernel,
    /// Total observations strictly below cutoff ($R_i < c$).
    pub n_left: usize,
    /// Total observations at or above cutoff ($R_i \ge c$).
    pub n_right: usize,
    /// Effective observations within $[c - h, c)$ on the left.
    pub n_eff_left: usize,
    /// Effective observations within $[c, c + h]$ on the right.
    pub n_eff_right: usize,
    /// First-stage treatment jump at cutoff (populated for Fuzzy RDD).
    pub first_stage_jump: Option<f64>,
    /// First-stage treatment jump SE (populated for Fuzzy RDD).
    pub first_stage_se: Option<f64>,
    /// First-stage treatment jump $z$-statistic (populated for Fuzzy RDD).
    pub first_stage_z: Option<f64>,
}

impl RddFit {
    /// Format conventional and CCT robust bias-corrected RD results as a [`SummaryTable`].
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let names = vec![
            "Conventional".to_owned(),
            "Bias-Corrected (Robust)".to_owned(),
        ];
        let estimates = vec![self.tau_conventional, self.tau_bias_corrected];
        let std_errors = vec![self.se_conventional, self.se_robust];
        let statistics = vec![self.z_conventional, self.z_robust];
        let p_values = vec![self.p_conventional, self.p_robust];
        let conf_int = vec![self.ci_conventional, self.ci_robust];

        let mut metadata = vec![
            (
                "Design".to_owned(),
                if self.is_fuzzy {
                    "Fuzzy RDD".to_owned()
                } else {
                    "Sharp RDD".to_owned()
                },
            ),
            ("Cutoff".to_owned(), format!("{:.4}", self.cutoff)),
            ("Kernel".to_owned(), format!("{:?}", self.kernel)),
            (
                "Poly orders (p, q)".to_owned(),
                format!("({}, {})", self.poly_order, self.bias_poly_order),
            ),
            (
                "Bandwidths (h, b)".to_owned(),
                format!("{:.4}, {:.4}", self.bandwidth, self.bias_bandwidth),
            ),
            (
                "N (left / right)".to_owned(),
                format!("{} / {}", self.n_left, self.n_right),
            ),
            (
                "N_eff (left / right)".to_owned(),
                format!("{} / {}", self.n_eff_left, self.n_eff_right),
            ),
        ];
        if let (Some(fs), Some(fs_se)) = (self.first_stage_jump, self.first_stage_se) {
            metadata.push((
                "First-stage jump".to_owned(),
                format!("{fs:.4} (SE={fs_se:.4})"),
            ));
        }
        let coefs = CoefTableInput {
            names: &names,
            estimates: &estimates,
            std_errors: &std_errors,
            statistics: &statistics,
            p_values: &p_values,
            conf_int: &conf_int,
        };
        build_summary_table(
            "Regression Discontinuity Results (CCT)",
            metadata,
            &coefs,
            Vec::new(),
        )
    }
}

/// Exact power-of-two equilibration factor $2^{\text{exp}}$ safe across normal and subnormal ranges.
#[derive(Clone, Copy)]
struct Pow2Equil {
    exp: i32,
    inv_scale: f64,
    use_mul: bool,
}

impl Pow2Equil {
    fn from_positive(val: f64) -> Self {
        let exp = if val >= f64::MIN_POSITIVE {
            let s = exact_pow2_scale(val);
            if s.is_finite() && s > 0.0 {
                pow2_exponent(s)
            } else {
                pow2_exponent(val)
            }
        } else {
            pow2_exponent(val)
        };
        let use_mul = (-1000..=1000).contains(&exp);
        let inv_scale = if use_mul {
            scale_by_pow2_exp(1.0, -exp)
        } else {
            1.0
        };
        Self {
            exp,
            inv_scale,
            use_mul,
        }
    }

    #[inline]
    fn identity() -> Self {
        Self {
            exp: 0,
            inv_scale: 1.0,
            use_mul: true,
        }
    }

    #[inline]
    fn scale(self, v: f64) -> f64 {
        if self.use_mul {
            v * self.inv_scale
        } else {
            scale_by_pow2_exp(v, -self.exp)
        }
    }

    #[inline]
    fn unscale(self, v: f64) -> f64 {
        scale_by_pow2_exp(v, self.exp)
    }
}

/// Maximum number of exterior nearest-neighbor / safeguard guard points kept per side
/// when pre-filtering observations before sorting.
const MAX_GUARD_PTS: usize = 16;

/// Maintain the `cap` lexicographically smallest `(abs_x, orig_idx)` observations strictly
/// outside an explicit bandwidth window in a fixed-capacity stack buffer.
#[inline]
fn push_guard_point(
    buf: &mut [(f64, usize); MAX_GUARD_PTS],
    len: &mut usize,
    cap: usize,
    val: (f64, usize),
) {
    if *len == cap {
        let last = buf[cap - 1];
        if val.0 > last.0 || (val.0 == last.0 && val.1 >= last.1) {
            return;
        }
    }
    let mut pos = *len;
    if pos < cap {
        *len += 1;
    } else {
        pos = cap - 1;
    }
    while pos > 0 {
        let prev = buf[pos - 1];
        if val.0 < prev.0 || (val.0 == prev.0 && val.1 < prev.1) {
            buf[pos] = prev;
            pos -= 1;
        } else {
            break;
        }
    }
    buf[pos] = val;
}

struct PreparedRddSides {
    left_idx: Vec<usize>,
    right_idx: Vec<usize>,
    x_left: Vec<f64>,
    y_left: Vec<f64>,
    x_right: Vec<f64>,
    y_right: Vec<f64>,
    h_s: f64,
    b_s: f64,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal helper bundling validated RDD inputs for the full-sample fallback path"
)]
fn prepare_full_rdd_sides(
    y: &[f64],
    running_var: &[f64],
    need_indices: bool,
    cutoff: f64,
    equil_x: Pow2Equil,
    y_anchor: f64,
    equil_y: Pow2Equil,
    n_left: usize,
    n_right: usize,
    p: usize,
    q: usize,
    config: &RddConfig,
) -> SoResult<PreparedRddSides> {
    let n = y.len();
    let mut x_centered_s = Vec::with_capacity(n);
    let mut left_pairs = Vec::with_capacity(n_left);
    let mut right_pairs = Vec::with_capacity(n_right);
    for (i, &r) in running_var.iter().enumerate() {
        let xc_s = equil_x.scale(r - cutoff);
        x_centered_s.push(xc_s);
        if xc_s < 0.0 {
            left_pairs.push((xc_s.abs(), i));
        } else {
            right_pairs.push((xc_s.abs(), i));
        }
    }
    left_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    right_pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut x_left = Vec::with_capacity(n_left);
    let mut y_left = Vec::with_capacity(n_left);
    let mut left_idx = if need_indices {
        Vec::with_capacity(n_left)
    } else {
        Vec::new()
    };
    for &(_, i) in &left_pairs {
        x_left.push(x_centered_s[i]);
        y_left.push(equil_y.scale(y[i] - y_anchor));
        if need_indices {
            left_idx.push(i);
        }
    }

    let mut x_right = Vec::with_capacity(n_right);
    let mut y_right = Vec::with_capacity(n_right);
    let mut right_idx = if need_indices {
        Vec::with_capacity(n_right)
    } else {
        Vec::new()
    };
    for &(_, i) in &right_pairs {
        x_right.push(x_centered_s[i]);
        y_right.push(equil_y.scale(y[i] - y_anchor));
        if need_indices {
            right_idx.push(i);
        }
    }

    let bw_data = RddBandwidthData {
        x_all: &x_centered_s,
        x_left: &x_left,
        y_left: &y_left,
        x_right: &x_right,
        y_right: &y_right,
        p,
        q,
        kernel: config.kernel,
    };
    let (h_raw, b_raw) = match (config.bandwidth, config.bias_bandwidth) {
        (Some(h), Some(b)) => (equil_x.scale(h), equil_x.scale(b)),
        (Some(h), None) => {
            let h_val = equil_x.scale(h);
            let (_, b_auto) = select_mse_bandwidths(&bw_data)?;
            (h_val, b_auto.max(h_val))
        }
        (None, Some(b)) => {
            let (h_auto, _) = select_mse_bandwidths(&bw_data)?;
            (h_auto, equil_x.scale(b))
        }
        (None, None) => select_mse_bandwidths(&bw_data)?,
    };

    let h_s = safeguard_bandwidth(h_raw, &x_left, &x_right, p + 3);
    let b_s = safeguard_bandwidth(b_raw.max(h_s), &x_left, &x_right, q + 3);

    Ok(PreparedRddSides {
        left_idx,
        right_idx,
        x_left,
        y_left,
        x_right,
        y_right,
        h_s,
        b_s,
    })
}

/// Sharp and Fuzzy Regression Discontinuity estimator (`rdrobust` parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct RddModel;

impl RddModel {
    /// Fit a Sharp (`treatment_opt = None`) or Fuzzy (`treatment_opt = Some(d)`) Regression
    /// Discontinuity model at `cutoff` with MSE-optimal bandwidth selection and CCT (2014)
    /// robust bias-corrected inference.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid inputs, non-finite data, insufficient observations on
    /// either side of the cutoff, or zero first-stage jump in Fuzzy RDD.
    pub fn fit(
        y: &[f64],
        running_var: &[f64],
        treatment_opt: Option<&[f64]>,
        cutoff: f64,
        config: &RddConfig,
    ) -> SoResult<RddFit> {
        let q = config.validate()?;
        let p = config.poly_order;
        let n = y.len();
        if n == 0 {
            return Err(SoError::InsufficientObservations {
                context: "RddModel::fit".to_owned(),
                required: 2 * (q + 4),
                actual: 0,
            });
        }
        if running_var.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "RddModel running_var".to_owned(),
                expected: n,
                actual: running_var.len(),
            });
        }
        if !cutoff.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "cutoff".to_owned(),
                index: 0,
            });
        }
        if let Some(d) = treatment_opt
            && d.len() != n
        {
            return Err(SoError::DimensionMismatch {
                context: "RddModel treatment".to_owned(),
                expected: n,
                actual: d.len(),
            });
        }

        // Single-pass finiteness + equilibration statistics + pre-sort window filtering when
        // both explicit bandwidths `(Some(h), Some(b))` are supplied.
        let use_window_filter = config.bandwidth.is_some()
            && config.bias_bandwidth.is_some()
            && config.nn_matches <= MAX_GUARD_PTS;
        let b_max_raw = match (config.bandwidth, config.bias_bandwidth) {
            (Some(h_in), Some(b_in)) => h_in.max(b_in),
            _ => 0.0,
        };
        let k_guard = config.nn_matches.max(q + 3);

        let mut n_left = 0usize;
        let mut n_right = 0usize;
        let mut max_abs_xc = 0.0_f64;
        let mut sum_sq_xc = 0.0_f64;
        let mut r_sum = 0.0_f64;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut y_sum = 0.0_f64;

        let mut left_in: Vec<(f64, usize)> = Vec::new();
        let mut right_in: Vec<(f64, usize)> = Vec::new();
        let mut left_guard = [(0.0_f64, 0usize); MAX_GUARD_PTS];
        let mut left_guard_len = 0usize;
        let mut right_guard = [(0.0_f64, 0usize); MAX_GUARD_PTS];
        let mut right_guard_len = 0usize;

        for (i, (&r, &yi)) in running_var.iter().zip(y.iter()).enumerate() {
            r_sum += r;
            y_sum += yi;
            if yi < y_min {
                y_min = yi;
            }
            if yi > y_max {
                y_max = yi;
            }
            let xc = r - cutoff;
            let ax = xc.abs();
            if ax > max_abs_xc {
                max_abs_xc = ax;
            }
            sum_sq_xc += xc * xc;
            if xc < 0.0 {
                n_left += 1;
                if use_window_filter {
                    if ax <= b_max_raw {
                        left_in.push((ax, i));
                    } else {
                        push_guard_point(&mut left_guard, &mut left_guard_len, k_guard, (ax, i));
                    }
                }
            } else {
                n_right += 1;
                if use_window_filter {
                    if ax <= b_max_raw {
                        right_in.push((ax, i));
                    } else {
                        push_guard_point(&mut right_guard, &mut right_guard_len, k_guard, (ax, i));
                    }
                }
            }
        }

        if !y_sum.is_finite() || !y_min.is_finite() || !y_max.is_finite() {
            validate_finite_slice("y", y)?;
        }
        if !r_sum.is_finite() || !max_abs_xc.is_finite() {
            validate_finite_slice("running_var", running_var)?;
        }
        if let Some(d) = treatment_opt {
            validate_finite_slice("treatment", d)?;
        }

        let min_side = q + 3;
        if n_left < min_side || n_right < min_side {
            return Err(SoError::InsufficientObservations {
                context: "RddModel observations per side of cutoff".to_owned(),
                required: min_side,
                actual: n_left.min(n_right),
            });
        }

        // Exact power-of-two equilibration of centered running variable and Sterbenz-anchored outcome.
        let nf_all = n as f64;
        if max_abs_xc == 0.0 {
            return Err(SoError::SingularMatrix(
                "RddModel: running variable has zero dispersion around cutoff".to_owned(),
            ));
        }
        let rms_x =
            if (1e-140..=1e140).contains(&max_abs_xc) && sum_sq_xc.is_finite() && sum_sq_xc > 0.0 {
                (sum_sq_xc / nf_all).sqrt()
            } else {
                let mut acc = L2NormAccumulator::new();
                for &r in running_var {
                    acc.add(r - cutoff);
                }
                acc.finish() / nf_all.sqrt()
            };
        if !rms_x.is_finite() || rms_x <= 0.0 {
            return Err(SoError::SingularMatrix(
                "RddModel: running variable has zero dispersion around cutoff".to_owned(),
            ));
        }
        let equil_x = Pow2Equil::from_positive(rms_x);

        let y_anchor = sterbenz_anchor(y_min, y_max);
        let span_y = (y_max - y_anchor) - (y_min - y_anchor);
        let half_span_y = 0.5 * (y_max - y_anchor) - 0.5 * (y_min - y_anchor);
        let max_abs_y = y_min.abs().max(y_max.abs());
        let equil_y = if span_y.is_finite() && span_y > 0.0 {
            Pow2Equil::from_positive(span_y)
        } else if half_span_y.is_finite() && half_span_y > 0.0 {
            Pow2Equil::from_positive(half_span_y)
        } else if max_abs_y.is_finite() && max_abs_y > 0.0 {
            Pow2Equil::from_positive(max_abs_y)
        } else {
            Pow2Equil::identity()
        };

        let need_indices = treatment_opt.is_some();
        let sides = if use_window_filter
            && let (Some(h_in), Some(b_in)) = (config.bandwidth, config.bias_bandwidth)
        {
            left_in.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            left_in.extend_from_slice(&left_guard[..left_guard_len]);
            right_in.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            right_in.extend_from_slice(&right_guard[..right_guard_len]);

            let h_raw = equil_x.scale(h_in);
            let b_raw = equil_x.scale(b_in);
            let b_max_s = h_raw.max(b_raw);
            let h_cand = safeguard_bandwidth_pairs(h_raw, &left_in, &right_in, p + 3, equil_x);
            let b_cand =
                safeguard_bandwidth_pairs(b_raw.max(h_cand), &left_in, &right_in, q + 3, equil_x);

            if b_cand <= b_max_s {
                let mut x_left = Vec::with_capacity(left_in.len());
                let mut y_left = Vec::with_capacity(left_in.len());
                let mut left_idx = if need_indices {
                    Vec::with_capacity(left_in.len())
                } else {
                    Vec::new()
                };
                for &(_, i) in &left_in {
                    x_left.push(equil_x.scale(running_var[i] - cutoff));
                    y_left.push(equil_y.scale(y[i] - y_anchor));
                    if need_indices {
                        left_idx.push(i);
                    }
                }

                let mut x_right = Vec::with_capacity(right_in.len());
                let mut y_right = Vec::with_capacity(right_in.len());
                let mut right_idx = if need_indices {
                    Vec::with_capacity(right_in.len())
                } else {
                    Vec::new()
                };
                for &(_, i) in &right_in {
                    x_right.push(equil_x.scale(running_var[i] - cutoff));
                    y_right.push(equil_y.scale(y[i] - y_anchor));
                    if need_indices {
                        right_idx.push(i);
                    }
                }

                PreparedRddSides {
                    left_idx,
                    right_idx,
                    x_left,
                    y_left,
                    x_right,
                    y_right,
                    h_s: h_cand,
                    b_s: b_cand,
                }
            } else {
                prepare_full_rdd_sides(
                    y,
                    running_var,
                    need_indices,
                    cutoff,
                    equil_x,
                    y_anchor,
                    equil_y,
                    n_left,
                    n_right,
                    p,
                    q,
                    config,
                )?
            }
        } else {
            prepare_full_rdd_sides(
                y,
                running_var,
                need_indices,
                cutoff,
                equil_x,
                y_anchor,
                equil_y,
                n_left,
                n_right,
                p,
                q,
                config,
            )?
        };

        let h_s = sides.h_s;
        let b_s = sides.b_s;
        let h = equil_x.unscale(h_s);
        let b = equil_x.unscale(b_s);

        // Compute linear smoother weights (l_conv, l_bc) truncated to active window lengths.
        let smoother_l = build_side_smoother(&sides.x_left, h_s, b_s, p, q, config.kernel)?;
        let smoother_r = build_side_smoother(&sides.x_right, h_s, b_s, p, q, config.kernel)?;

        let mu_l_conv = dot(&smoother_l.w_conv, &sides.y_left[..smoother_l.n_eff_h])?;
        let mu_r_conv = dot(&smoother_r.w_conv, &sides.y_right[..smoother_r.n_eff_h])?;
        let mu_l_bc = dot(&smoother_l.w_bc, &sides.y_left[..smoother_l.n_eff_b])?;
        let mu_r_bc = dot(&smoother_r.w_bc, &sides.y_right[..smoother_r.n_eff_b])?;

        let tau_y_conv = mu_r_conv - mu_l_conv;
        let tau_y_bc = mu_r_bc - mu_l_bc;

        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let level = 1.0 - config.alpha;

        if let Some(d) = treatment_opt {
            let mut d_min = f64::INFINITY;
            let mut d_max = f64::NEG_INFINITY;
            for &di in d {
                if di < d_min {
                    d_min = di;
                }
                if di > d_max {
                    d_max = di;
                }
            }
            let d_anchor = sterbenz_anchor(d_min, d_max);
            let span_d = (d_max - d_anchor) - (d_min - d_anchor);
            let half_span_d = 0.5 * (d_max - d_anchor) - 0.5 * (d_min - d_anchor);
            let max_abs_d = d_min.abs().max(d_max.abs());
            let equil_d = if span_d.is_finite() && span_d > 0.0 {
                Pow2Equil::from_positive(span_d)
            } else if half_span_d.is_finite() && half_span_d > 0.0 {
                Pow2Equil::from_positive(half_span_d)
            } else if max_abs_d.is_finite() && max_abs_d > 0.0 {
                Pow2Equil::from_positive(max_abs_d)
            } else {
                Pow2Equil::identity()
            };

            // Fuzzy RDD: local 2SLS ratio tau = tau_Y / tau_D with CCT Delta-method bias correction & variance.
            let d_left: Vec<f64> = sides
                .left_idx
                .iter()
                .map(|&i| equil_d.scale(d[i] - d_anchor))
                .collect();
            let d_right: Vec<f64> = sides
                .right_idx
                .iter()
                .map(|&i| equil_d.scale(d[i] - d_anchor))
                .collect();

            let d_l_conv = dot(&smoother_l.w_conv, &d_left[..smoother_l.n_eff_h])?;
            let d_r_conv = dot(&smoother_r.w_conv, &d_right[..smoother_r.n_eff_h])?;
            let d_l_bc = dot(&smoother_l.w_bc, &d_left[..smoother_l.n_eff_b])?;
            let d_r_bc = dot(&smoother_r.w_bc, &d_right[..smoother_r.n_eff_b])?;

            let tau_d_conv = d_r_conv - d_l_conv;
            let tau_d_bc = d_r_bc - d_l_bc;
            if tau_d_conv.abs() <= 1e-10 {
                return Err(SoError::SingularMatrix(
                    "Fuzzy RDD first-stage treatment discontinuity at cutoff is numerically zero"
                        .to_owned(),
                ));
            }

            let tau_conv_s = tau_y_conv / tau_d_conv;
            // CCT (2014) Eq. (12) linearized bias-corrected Fuzzy RD estimator:
            let bias_y = tau_y_conv - tau_y_bc;
            let bias_d = tau_d_conv - tau_d_bc;
            let tau_bc_s = tau_conv_s - (bias_y - tau_conv_s * bias_d) / tau_d_conv;

            // Linearized outcome U_i = Y_i - tau_conv * D_i for exact Delta-method variances.
            let u_left: Vec<f64> = sides
                .y_left
                .iter()
                .zip(d_left.iter())
                .map(|(&yi, &di)| yi - tau_conv_s * di)
                .collect();
            let u_right: Vec<f64> = sides
                .y_right
                .iter()
                .zip(d_right.iter())
                .map(|(&yi, &di)| yi - tau_conv_s * di)
                .collect();

            let var_u_l = estimate_side_sigma2(
                &sides.x_left,
                &u_left,
                smoother_l.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;
            let var_u_r = estimate_side_sigma2(
                &sides.x_right,
                &u_right,
                smoother_r.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;
            let var_d_l = estimate_side_sigma2(
                &sides.x_left,
                &d_left,
                smoother_l.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;
            let var_d_r = estimate_side_sigma2(
                &sides.x_right,
                &d_right,
                smoother_r.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;

            let inv_td = 1.0 / tau_d_conv.abs();
            let se_conv_s = inv_td
                * weighted_l2_norm(&smoother_l.w_conv, &var_u_l[..smoother_l.n_eff_h])?.hypot(
                    weighted_l2_norm(&smoother_r.w_conv, &var_u_r[..smoother_r.n_eff_h])?,
                );
            let se_robust_s = inv_td
                * weighted_l2_norm(&smoother_l.w_bc, &var_u_l)?
                    .hypot(weighted_l2_norm(&smoother_r.w_bc, &var_u_r)?);
            let fs_se_s =
                weighted_l2_norm(&smoother_l.w_conv, &var_d_l[..smoother_l.n_eff_h])?.hypot(
                    weighted_l2_norm(&smoother_r.w_conv, &var_d_r[..smoother_r.n_eff_h])?,
                );
            let fs_z = if fs_se_s > 0.0 {
                tau_d_conv / fs_se_s
            } else {
                0.0
            };

            let e_tau = equil_y.exp - equil_d.exp;
            let tau_conv = scale_by_pow2_exp(tau_conv_s, e_tau);
            let tau_bc = scale_by_pow2_exp(tau_bc_s, e_tau);
            let se_conv = scale_by_pow2_exp(se_conv_s, e_tau);
            let se_robust = scale_by_pow2_exp(se_robust_s, e_tau);
            let fs_jump = equil_d.unscale(tau_d_conv);
            let fs_se = equil_d.unscale(fs_se_s);
            if !tau_conv.is_finite()
                || !tau_bc.is_finite()
                || !se_conv.is_finite()
                || !se_robust.is_finite()
                || !fs_jump.is_finite()
                || !fs_se.is_finite()
            {
                return Err(SoError::NumericalInstability(
                    "Fuzzy RDD estimate or standard error overflows f64 range".to_owned(),
                ));
            }

            let z_conv = if se_conv_s > 0.0 {
                tau_conv_s / se_conv_s
            } else {
                0.0
            };
            let p_conv = normal_two_sided_p(z_conv);
            let ci_conv = ConfInt::new(
                tau_conv - z_crit * se_conv,
                tau_conv + z_crit * se_conv,
                level,
            )?;

            let z_rob = if se_robust_s > 0.0 {
                tau_bc_s / se_robust_s
            } else {
                0.0
            };
            let p_rob = normal_two_sided_p(z_rob);
            let ci_rob = ConfInt::new(
                tau_bc - z_crit * se_robust,
                tau_bc + z_crit * se_robust,
                level,
            )?;

            Ok(RddFit {
                is_fuzzy: true,
                tau_conventional: tau_conv,
                se_conventional: se_conv,
                z_conventional: z_conv,
                p_conventional: p_conv,
                ci_conventional: ci_conv,
                tau_bias_corrected: tau_bc,
                bias_estimate: tau_conv - tau_bc,
                se_robust,
                z_robust: z_rob,
                p_robust: p_rob,
                ci_robust: ci_rob,
                bandwidth: h,
                bias_bandwidth: b,
                cutoff,
                poly_order: p,
                bias_poly_order: q,
                kernel: config.kernel,
                n_left,
                n_right,
                n_eff_left: smoother_l.n_eff_h,
                n_eff_right: smoother_r.n_eff_h,
                first_stage_jump: Some(fs_jump),
                first_stage_se: Some(fs_se),
                first_stage_z: Some(fs_z),
            })
        } else {
            // Sharp RDD: exact CCT conventional and robust bias-corrected variances.
            let var_l = estimate_side_sigma2(
                &sides.x_left,
                &sides.y_left,
                smoother_l.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;
            let var_r = estimate_side_sigma2(
                &sides.x_right,
                &sides.y_right,
                smoother_r.n_eff_b,
                config.nn_matches,
                b_s,
                p,
                config.kernel,
            )?;

            let se_conv_s =
                weighted_l2_norm(&smoother_l.w_conv, &var_l[..smoother_l.n_eff_h])?.hypot(
                    weighted_l2_norm(&smoother_r.w_conv, &var_r[..smoother_r.n_eff_h])?,
                );
            let se_robust_s = weighted_l2_norm(&smoother_l.w_bc, &var_l)?
                .hypot(weighted_l2_norm(&smoother_r.w_bc, &var_r)?);

            let tau_conv = equil_y.unscale(tau_y_conv);
            let tau_bc = equil_y.unscale(tau_y_bc);
            let se_conv = equil_y.unscale(se_conv_s);
            let se_robust = equil_y.unscale(se_robust_s);
            if !tau_conv.is_finite()
                || !tau_bc.is_finite()
                || !se_conv.is_finite()
                || !se_robust.is_finite()
            {
                return Err(SoError::NumericalInstability(
                    "Sharp RDD estimate or standard error overflows f64 range".to_owned(),
                ));
            }

            let z_conv = if se_conv_s > 0.0 {
                tau_y_conv / se_conv_s
            } else {
                0.0
            };
            let p_conv = normal_two_sided_p(z_conv);
            let ci_conv = ConfInt::new(
                tau_conv - z_crit * se_conv,
                tau_conv + z_crit * se_conv,
                level,
            )?;

            let z_rob = if se_robust_s > 0.0 {
                tau_y_bc / se_robust_s
            } else {
                0.0
            };
            let p_rob = normal_two_sided_p(z_rob);
            let ci_rob = ConfInt::new(
                tau_bc - z_crit * se_robust,
                tau_bc + z_crit * se_robust,
                level,
            )?;

            Ok(RddFit {
                is_fuzzy: false,
                tau_conventional: tau_conv,
                se_conventional: se_conv,
                z_conventional: z_conv,
                p_conventional: p_conv,
                ci_conventional: ci_conv,
                tau_bias_corrected: tau_bc,
                bias_estimate: tau_conv - tau_bc,
                se_robust,
                z_robust: z_rob,
                p_robust: p_rob,
                ci_robust: ci_rob,
                bandwidth: h,
                bias_bandwidth: b,
                cutoff,
                poly_order: p,
                bias_poly_order: q,
                kernel: config.kernel,
                n_left,
                n_right,
                n_eff_left: smoother_l.n_eff_h,
                n_eff_right: smoother_r.n_eff_h,
                first_stage_jump: None,
                first_stage_se: None,
                first_stage_z: None,
            })
        }
    }
}

struct SideSmoother {
    w_conv: Vec<f64>,
    w_bc: Vec<f64>,
    n_eff_h: usize,
    n_eff_b: usize,
}

/// Construct exact normalized-coordinate linear smoother weights for conventional ($\ell^{\text{conv}}$)
/// and CCT (2014) bias-corrected ($\ell^{\text{bc}}$) boundary estimators on one side of the cutoff.
///
/// Exploits the sorted-$|x|$ ordering of `x_side` and Hankel moment structure of $\Gamma_p$, $\theta_p$,
/// and $\Gamma_q$ (`p <= 3`, `q <= 4`) to accumulate both Gram matrices in a single stack-allocated
/// pass, breaking immediately at $|x_i| \ge b$ and returning truncated weight slices of lengths
/// `n_eff_h` and `n_eff_b`.
fn build_side_smoother(
    x_side: &[f64],
    h: f64,
    b: f64,
    p: usize,
    q: usize,
    kernel: RddKernel,
) -> SoResult<SideSmoother> {
    let dp = p + 1;
    let dq = q + 1;
    let max_pow_p = 2 * p + 1;
    let max_pow_q = 2 * q;

    let mut moments_p = [0.0_f64; 8];
    let mut moments_q = [0.0_f64; 9];
    let mut n_eff_h = 0usize;
    let mut n_eff_b = 0usize;
    let mut distinct_h = 0usize;
    let mut distinct_b = 0usize;
    let mut last_h_x = f64::NAN;
    let mut last_b_x = f64::NAN;

    for &xi in x_side {
        let v = xi / b;
        let kb = kernel.eval(v);
        if kb <= 0.0 {
            break;
        }
        n_eff_b += 1;
        if distinct_b == 0 || xi != last_b_x {
            distinct_b += 1;
            last_b_x = xi;
        }
        let mut term_q = kb;
        for slot in &mut moments_q[..=max_pow_q] {
            *slot += term_q;
            term_q *= v;
        }

        let u = xi / h;
        let kh = kernel.eval(u);
        if kh > 0.0 {
            n_eff_h += 1;
            if distinct_h == 0 || xi != last_h_x {
                distinct_h += 1;
                last_h_x = xi;
            }
            let mut term_p = kh;
            for slot in &mut moments_p[..=max_pow_p] {
                *slot += term_p;
                term_p *= u;
            }
        }
    }

    if n_eff_h < dp {
        return Err(SoError::InsufficientObservations {
            context: "RDD main bandwidth effective observations".to_owned(),
            required: dp,
            actual: n_eff_h,
        });
    }
    if distinct_h < dp {
        return Err(SoError::SingularMatrix(format!(
            "RDD main bandwidth contains only {distinct_h} distinct support point(s) for polynomial order {p} (need >= {dp})"
        )));
    }
    let gamma_p = Mat::from_fn(dp, dp, |r, c| moments_p[r + c]);
    let gamma_p_inv = invert_symmetric(gamma_p.as_ref())?;

    // Row 0 of gamma_p_inv: e_0' Gamma_p^{-1}, and bias loading e_0' Gamma_p^{-1} theta_p.
    let mut e0_gp_inv = [0.0_f64; 4];
    let mut bias_loading = 0.0_f64;
    for (j, slot) in e0_gp_inv[..dp].iter_mut().enumerate() {
        let g0j = gamma_p_inv[(0, j)];
        *slot = g0j;
        bias_loading += g0j * moments_p[dp + j];
    }

    if n_eff_b < dq {
        return Err(SoError::InsufficientObservations {
            context: "RDD bias bandwidth effective observations".to_owned(),
            required: dq,
            actual: n_eff_b,
        });
    }
    if distinct_b < dq {
        return Err(SoError::SingularMatrix(format!(
            "RDD bias bandwidth contains only {distinct_b} distinct support point(s) for bias polynomial order {q} (need >= {dq})"
        )));
    }
    let gamma_q = Mat::from_fn(dq, dq, |r, c| moments_q[r + c]);
    let gamma_q_inv = invert_symmetric(gamma_q.as_ref())?;

    // Row (p + 1) of gamma_q_inv extracts beta_{q, p+1} = b^{p+1} m^{(p+1)}(c) / (p+1)!.
    let mut ep1_gq_inv = [0.0_f64; 5];
    for (j, slot) in ep1_gq_inv[..dq].iter_mut().enumerate() {
        *slot = gamma_q_inv[(p + 1, j)];
    }
    let bias_scale = (h / b).powi((p + 1) as i32) * bias_loading;

    let mut w_conv = Vec::with_capacity(n_eff_h);
    let mut w_bc = Vec::with_capacity(n_eff_b);
    for (i, &xi) in x_side[..n_eff_b].iter().enumerate() {
        let l_c = if i < n_eff_h {
            let u = xi / h;
            let kh = kernel.eval(u);
            let mut dot_p = 0.0_f64;
            let mut u_pow = 1.0_f64;
            for &coef in &e0_gp_inv[..dp] {
                dot_p += coef * u_pow;
                u_pow *= u;
            }
            let lc = kh * dot_p;
            w_conv.push(lc);
            lc
        } else {
            0.0
        };

        let v = xi / b;
        let kb = kernel.eval(v);
        let mut dot_q = 0.0_f64;
        let mut v_pow = 1.0_f64;
        for &coef in &ep1_gq_inv[..dq] {
            dot_q += coef * v_pow;
            v_pow *= v;
        }
        let l_bias = bias_scale * kb * dot_q;
        w_bc.push(l_c - l_bias);
    }

    Ok(SideSmoother {
        w_conv,
        w_bc,
        n_eff_h,
        n_eff_b,
    })
}

/// CCT (2014) same-side nearest-neighbor conditional variance estimator $\hat{\sigma}_i^2$
/// evaluated strictly on the `n_eval` active observations (`0..n_eval`), or HC2 local
/// polynomial residual variance when `nn_matches == 0`.
fn estimate_side_sigma2(
    x_sorted_by_abs: &[f64],
    y_sorted_by_abs: &[f64],
    n_eval: usize,
    nn_matches: usize,
    bandwidth: f64,
    poly_order: usize,
    kernel: RddKernel,
) -> SoResult<Vec<f64>> {
    let m = x_sorted_by_abs.len();
    if nn_matches > 0 && m > nn_matches {
        // Because x_sorted_by_abs is monotonic in |x| on one side of 0, distances expand
        // monotonically outward from `i` in both directions: O(n_eval * J) zero-allocation
        // two-pointer selection breaking ties in favor of the closer-to-cutoff left side.
        let j_cnt = nn_matches.min(m - 1);
        let inv_j = 1.0 / (j_cnt as f64);
        let factor = (j_cnt as f64) / ((j_cnt + 1) as f64);
        let mut out = vec![0.0_f64; n_eval];
        for (i, slot) in out.iter_mut().enumerate() {
            let xi = x_sorted_by_abs[i];
            let mut left = i;
            let mut right = i + 1;
            let mut y_sum = 0.0_f64;
            let mut picked = 0usize;
            while picked < j_cnt {
                let pick_left = if left == 0 {
                    false
                } else if right >= m {
                    true
                } else {
                    let dl = (xi - x_sorted_by_abs[left - 1]).abs();
                    let dr = (x_sorted_by_abs[right] - xi).abs();
                    dl <= dr
                };
                if pick_left {
                    let x_cand = x_sorted_by_abs[left - 1];
                    if left == 1 || x_sorted_by_abs[left - 2] != x_cand {
                        left -= 1;
                        y_sum += y_sorted_by_abs[left];
                        picked += 1;
                    } else {
                        let mut run_start = left - 2;
                        while run_start > 0 && x_sorted_by_abs[run_start - 1] == x_cand {
                            run_start -= 1;
                        }
                        let take = (left - run_start).min(j_cnt - picked);
                        for &yv in &y_sorted_by_abs[run_start..run_start + take] {
                            y_sum += yv;
                        }
                        picked += take;
                        left = run_start;
                    }
                } else {
                    y_sum += y_sorted_by_abs[right];
                    right += 1;
                    picked += 1;
                }
            }
            let diff = y_sorted_by_abs[i] - y_sum * inv_j;
            *slot = factor * diff * diff;
        }
        return Ok(out);
    }

    // Fallback: HC2 local polynomial residual variance on the active prefix `0..n_eval`.
    let na = n_eval;
    let d = poly_order + 1;
    if na <= d {
        let mean_y = y_sorted_by_abs.iter().sum::<f64>() / (m as f64);
        let var = y_sorted_by_abs
            .iter()
            .map(|&v| (v - mean_y).powi(2))
            .sum::<f64>()
            / ((m.saturating_sub(1)).max(1) as f64);
        return Ok(vec![var; na]);
    }
    let mut xw = Mat::<f64>::zeros(na, d);
    let mut yw = vec![0.0_f64; na];
    for r in 0..na {
        let u = x_sorted_by_abs[r] / bandwidth;
        let sw = kernel.eval(u).sqrt();
        yw[r] = sw * y_sorted_by_abs[r];
        let mut up = 1.0_f64;
        for c in 0..d {
            xw[(r, c)] = sw * up;
            up *= u;
        }
    }
    let qr = ColPivQrSolver::factor(xw.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&yw))?.as_ref());
    let hat = qr.hat_diag()?;
    let mut out = vec![0.0_f64; na];
    for (r, slot) in out.iter_mut().enumerate() {
        let u = x_sorted_by_abs[r] / bandwidth;
        let mut pred = 0.0_f64;
        let mut up = 1.0_f64;
        for &bj in &beta {
            pred += bj * up;
            up *= u;
        }
        let e = y_sorted_by_abs[r] - pred;
        let denom = (1.0 - hat[r]).max(0.1);
        *slot = (e * e) / denom;
    }
    Ok(out)
}

struct RddBandwidthData<'a> {
    x_all: &'a [f64],
    x_left: &'a [f64],
    y_left: &'a [f64],
    x_right: &'a [f64],
    y_right: &'a [f64],
    p: usize,
    q: usize,
    kernel: RddKernel,
}

/// MSE-optimal CCT / Imbens–Kalyanaraman bandwidth selector for main $h$ and bias $b$.
fn select_mse_bandwidths(d: &RddBandwidthData<'_>) -> SoResult<(f64, f64)> {
    let x_all = d.x_all;
    let x_left = d.x_left;
    let y_left = d.y_left;
    let x_right = d.x_right;
    let y_right = d.y_right;
    let p = d.p;
    let q = d.q;
    let kernel = d.kernel;
    let n = x_all.len();
    let nf = n as f64;
    let mean_x = x_all.iter().sum::<f64>() / nf;
    let sd_x = (x_all.iter().map(|&v| (v - mean_x).powi(2)).sum::<f64>() / ((n - 1).max(1) as f64))
        .max(1e-12)
        .sqrt();
    let iqr_x = (quantile_type7(x_all, 0.75)? - quantile_type7(x_all, 0.25)?).max(1e-12);
    let scale_x = sd_x.min(iqr_x / 1.349).max(1e-8);

    // 1. Silverman boundary density estimate f_hat(c).
    let h_dens = 1.06 * scale_x * nf.powf(-0.2);
    let inv_sqrt_2pi = 0.398_942_280_401_432_7_f64;
    let f_c = (x_all
        .iter()
        .map(|&xi| {
            let z = xi / h_dens;
            inv_sqrt_2pi * (-0.5 * z * z).exp()
        })
        .sum::<f64>()
        / (nf * h_dens))
        .max(1e-8);

    // 2. Pilot conditional variances sigma_-^2(c), sigma_+^2(c) via local linear fit within h_pilot.
    let h_pilot = safeguard_bandwidth(1.84 * scale_x * nf.powf(-0.2), x_left, x_right, p + 4);
    let sigma2_l = pilot_side_variance(x_left, y_left, h_pilot, p)?;
    let sigma2_r = pilot_side_variance(x_right, y_right, h_pilot, p)?;

    // 3. Pilot (p + 1)-th derivatives m_-(p+1)(c) and m_+(p+1)(c) + IK curvature regularization.
    let h_deriv = safeguard_bandwidth(
        2.5 * scale_x * nf.powf(-1.0 / ((2 * q + 3) as f64)),
        x_left,
        x_right,
        q + 4,
    );
    let (m_p1_l, n_l_d) = pilot_side_derivative(x_left, y_left, h_deriv, q, p + 1)?;
    let (m_p1_r, n_r_d) = pilot_side_derivative(x_right, y_right, h_deriv, q, p + 1)?;

    let (bias_c, var_c) = kernel.mse_constants(p)?;
    let fact_p1 = factorial(p + 1);
    let bias_diff = (bias_c / fact_p1) * (m_p1_r - m_p1_l);
    let r_reg_l = 3.0 * sigma2_l / ((n_l_d.max(1) as f64) * h_deriv.powi((2 * p + 2) as i32));
    let r_reg_r = 3.0 * sigma2_r / ((n_r_d.max(1) as f64) * h_deriv.powi((2 * p + 2) as i32));
    let reg_term = (bias_c * bias_c) * (r_reg_l + r_reg_r);

    let num = var_c * (sigma2_l + sigma2_r) / f_c;
    let den = (2.0 * ((p + 1) as f64) * bias_diff * bias_diff + reg_term).max(1e-12);
    let exp_h = 1.0 / ((2 * p + 3) as f64);
    let h_mse = (num / (den * nf)).powf(exp_h);

    // Clamp h_mse to a sensible span relative to observed running-variable support.
    let max_span_l = x_left.last().map_or(scale_x, |v| v.abs());
    let max_span_r = x_right.last().map_or(scale_x, |v| v.abs());
    let max_span = max_span_l.min(max_span_r).max(1e-6);
    let h_clamped = h_mse.clamp(0.05 * scale_x * nf.powf(-exp_h), max_span);

    // Pilot bias bandwidth b_mse >= h_mse with CCT optimal rate n^{-1/(2q+3)}.
    let exp_b = 1.0 / ((2 * q + 3) as f64);
    let b_raw = (h_clamped * nf.powf(exp_h - exp_b)).clamp(h_clamped, max_span);

    Ok((h_clamped, b_raw))
}

fn factorial(k: usize) -> f64 {
    let mut acc = 1.0_f64;
    for i in 2..=k {
        acc *= i as f64;
    }
    acc
}

fn safeguard_bandwidth(h: f64, x_left: &[f64], x_right: &[f64], min_pts: usize) -> f64 {
    let idx_l = min_pts.min(x_left.len()).saturating_sub(1);
    let idx_r = min_pts.min(x_right.len()).saturating_sub(1);
    let min_l = x_left[idx_l].abs() * 1.05 + 1e-12;
    let min_r = x_right[idx_r].abs() * 1.05 + 1e-12;
    h.max(min_l).max(min_r)
}

fn safeguard_bandwidth_pairs(
    h: f64,
    left_pairs: &[(f64, usize)],
    right_pairs: &[(f64, usize)],
    min_pts: usize,
    equil_x: Pow2Equil,
) -> f64 {
    let idx_l = min_pts.min(left_pairs.len()).saturating_sub(1);
    let idx_r = min_pts.min(right_pairs.len()).saturating_sub(1);
    let min_l = equil_x.scale(left_pairs[idx_l].0) * 1.05 + 1e-12;
    let min_r = equil_x.scale(right_pairs[idx_r].0) * 1.05 + 1e-12;
    h.max(min_l).max(min_r)
}

fn pilot_side_variance(x_side: &[f64], y_side: &[f64], h: f64, p: usize) -> SoResult<f64> {
    let m = x_side.partition_point(|&v| v.abs() <= h);
    let d = p + 1;
    if m <= d {
        let mean = y_side.iter().sum::<f64>() / (y_side.len() as f64);
        let var = y_side.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
            / ((y_side.len().saturating_sub(1)).max(1) as f64);
        return Ok(var.max(1e-12));
    }
    let mut x_mat = Mat::<f64>::zeros(m, d);
    let y_vec = &y_side[..m];
    for (r, &xi) in x_side[..m].iter().enumerate() {
        let u = xi / h;
        let mut up = 1.0_f64;
        for c in 0..d {
            x_mat[(r, c)] = up;
            up *= u;
        }
    }
    let qr = ColPivQrSolver::factor(x_mat.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y_vec))?.as_ref());
    let pred = mat_vec_mul(x_mat.as_ref(), &beta)?;
    let rss: f64 = y_vec
        .iter()
        .zip(pred.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum();
    Ok((rss / ((m - qr.rank().min(m - 1)) as f64)).max(1e-12))
}

fn pilot_side_derivative(
    x_side: &[f64],
    y_side: &[f64],
    h: f64,
    poly_order: usize,
    deriv_order: usize,
) -> SoResult<(f64, usize)> {
    let m = x_side.partition_point(|&v| v.abs() <= h);
    let d = poly_order + 1;
    if m < d {
        return Ok((0.0, m));
    }
    let mut x_mat = Mat::<f64>::zeros(m, d);
    let y_vec = &y_side[..m];
    for (r, &xi) in x_side[..m].iter().enumerate() {
        let u = xi / h;
        let mut up = 1.0_f64;
        for c in 0..d {
            x_mat[(r, c)] = up;
            up *= u;
        }
    }
    let qr = ColPivQrSolver::factor(x_mat.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(y_vec))?.as_ref());
    // beta[k] is m^{(k)}(0) * h^k / k! => m^{(k)}(0) = k! * beta[k] / h^k.
    let deriv = factorial(deriv_order) * beta[deriv_order] / h.powi(deriv_order as i32);
    Ok((deriv, m))
}

// ============================================================================
// 3. Cattaneo–Jansson–Ma (2020) Density Discontinuity Manipulation Test
// ============================================================================

/// Result of [`rdd_density_test`] (Cattaneo, Jansson & Ma 2020 local polynomial CDF density test).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RddDensityTestResult {
    /// Estimated boundary density from the left $\hat{f}_-(c)$.
    pub density_left: f64,
    /// Estimated boundary density from the right $\hat{f}_+(c)$.
    pub density_right: f64,
    /// Density discontinuity jump $\hat{f}_+(c) - \hat{f}_-(c)$.
    pub diff: f64,
    /// Asymptotic standard error of $\hat{f}_+(c) - \hat{f}_-(c)$.
    pub std_error: f64,
    /// Two-sided $z$-statistic $(\hat{f}_+(c) - \hat{f}_-(c)) / \widehat{\mathrm{SE}}$.
    pub t_statistic: f64,
    /// Two-sided $p$-value testing $H_0: f_+(c) = f_-(c)$ (no manipulation).
    pub p_value: f64,
    /// Bandwidth used on the left side.
    pub bandwidth_left: f64,
    /// Bandwidth used on the right side.
    pub bandwidth_right: f64,
    /// Total observations below cutoff.
    pub n_left: usize,
    /// Total observations at or above cutoff.
    pub n_right: usize,
    /// Effective observations within the left bandwidth.
    pub n_eff_left: usize,
    /// Effective observations within the right bandwidth.
    pub n_eff_right: usize,
    /// Standardized [`HypothesisTest`] wrapper.
    pub test: HypothesisTest,
}

/// Cattaneo, Jansson & Ma (2020) local polynomial CDF-based density discontinuity test
/// (manipulation test at `cutoff` with zero pre-binning).
///
/// Uses the restricted CJM (2020) formulation (`rddensity` default: imposing CDF continuity
/// $F_-(c) = F_+(c) = \hat{F}_n(c)$ at the cutoff) via Triangular-kernel local quadratic ($p = 2$)
/// regression of $\hat{F}_n(x_i) - \hat{F}_n(c)$ on powers $[u, u^2]$ on each side, paired with
/// the exact $O(n \log n)$ U-statistic empirical-CDF influence-function variance estimator.
///
/// # Errors
///
/// Returns [`SoError`] on non-finite inputs or fewer than 10 observations on either side of `cutoff`.
pub fn rdd_density_test(running_var: &[f64], cutoff: f64) -> SoResult<RddDensityTestResult> {
    let n = running_var.len();
    if n < 20 {
        return Err(SoError::InsufficientObservations {
            context: "rdd_density_test".to_owned(),
            required: 20,
            actual: n,
        });
    }
    if !cutoff.is_finite() {
        return Err(SoError::NonFiniteInput {
            name: "cutoff".to_owned(),
            index: 0,
        });
    }
    validate_finite_slice("running_var", running_var)?;

    // Center, equilibrate by exact power of two, and sort all observations in ascending order.
    let xs_raw: Vec<f64> = running_var.iter().map(|&r| r - cutoff).collect();
    let nf = n as f64;
    let rms_x = l2_norm(&xs_raw) / nf.sqrt();
    if !rms_x.is_finite() || rms_x <= 0.0 {
        return Err(SoError::SingularMatrix(
            "rdd_density_test: running variable has zero dispersion around cutoff".to_owned(),
        ));
    }
    let s_x = exact_pow2_scale(rms_x);
    let inv_sx = 1.0 / s_x;
    let mut xs: Vec<f64> = xs_raw.iter().map(|&v| v * inv_sx).collect();
    xs.sort_by(f64::total_cmp);

    let split = xs.partition_point(|&v| v < 0.0);
    let n_left = split;
    let n_right = n - split;
    if n_left < 10 || n_right < 10 {
        return Err(SoError::InsufficientObservations {
            context: "rdd_density_test observations per side".to_owned(),
            required: 10,
            actual: n_left.min(n_right),
        });
    }

    let x_left = &xs[..split];
    let x_right = &xs[split..];

    // Mirror-symmetric cutoff-centered empirical CDF increments handling ties cleanly:
    //   left:  dy_l[i] = -#{j in left  : x_left[j]  >= x_left[i]}  / n
    //   right: dy_r[i] = +#{j in right : x_right[j] <= x_right[i]} / n
    let mut dy_left = vec![0.0_f64; n_left];
    let mut idx = 0usize;
    while idx < n_left {
        let mut end = idx + 1;
        while end < n_left && (x_left[end] - x_left[idx]).abs() <= 0.0 {
            end += 1;
        }
        let val = -((n_left - idx) as f64) / nf;
        for slot in &mut dy_left[idx..end] {
            *slot = val;
        }
        idx = end;
    }

    let mut dy_right = vec![0.0_f64; n_right];
    idx = 0;
    while idx < n_right {
        let mut end = idx + 1;
        while end < n_right && (x_right[end] - x_right[idx]).abs() <= 0.0 {
            end += 1;
        }
        let val = (end as f64) / nf;
        for slot in &mut dy_right[idx..end] {
            *slot = val;
        }
        idx = end;
    }

    // Full-sample robust scale for CJM local quadratic (p = 2) bandwidth selection.
    let mean_all = xs.iter().sum::<f64>() / nf;
    let sd_all = (xs.iter().map(|&v| (v - mean_all).powi(2)).sum::<f64>() / (nf - 1.0))
        .max(1e-12)
        .sqrt();
    let iqr_all = (quantile_type7(&xs, 0.75)? - quantile_type7(&xs, 0.25)?).max(1e-12);
    let scale_all = sd_all.min(iqr_all / 1.349).max(1e-8);
    let h_base = 2.2 * scale_all * nf.powf(-0.2);

    let bw_left = clamp_cjm_bandwidth(h_base, x_left, true);
    let bw_right = clamp_cjm_bandwidth(h_base, x_right, false);

    // Restricted CJM local quadratic (order p = 2, powers [u, u^2] through origin at cutoff).
    let (f_left, w_left, n_eff_left) = cjm_restricted_cdf_slope(x_left, &dy_left, bw_left, 2)?;
    let (f_right, w_right, n_eff_right) =
        cjm_restricted_cdf_slope(x_right, &dy_right, bw_right, 2)?;

    // Exact O(n) U-statistic influence function Z_j satisfying (1/n) sum_j Z_j == f_right - f_left:
    //   left  j: Z_j = +sum_{i in left  : x_left[i]  <= x_left[j]}  w_left[i]  (forward prefix sum)
    //   right j: Z_j = +sum_{i in right : x_right[i] >= x_right[j]} w_right[i] (backward suffix sum)
    let mut z_inf = vec![0.0_f64; n];

    let mut prefix = 0.0_f64;
    let mut pos = 0usize;
    while pos < n_left {
        let mut end = pos + 1;
        while end < n_left && (x_left[end] - x_left[pos]).abs() <= 0.0 {
            end += 1;
        }
        for &wl in &w_left[pos..end] {
            prefix += wl;
        }
        for slot in &mut z_inf[pos..end] {
            *slot = prefix;
        }
        pos = end;
    }

    let mut suffix = 0.0_f64;
    let mut rpos = n_right;
    while rpos > 0 {
        let end = rpos;
        let x_val = x_right[end - 1];
        let mut start = end - 1;
        while start > 0 && (x_right[start - 1] - x_val).abs() <= 0.0 {
            start -= 1;
        }
        for &wr in &w_right[start..end] {
            suffix += wr;
        }
        for slot in &mut z_inf[(split + start)..(split + end)] {
            *slot = suffix;
        }
        rpos = start;
    }

    let z_mean = z_inf.iter().sum::<f64>() / nf;
    let var_z = z_inf.iter().map(|&zi| (zi - z_mean).powi(2)).sum::<f64>() / (nf * (nf - 1.0));
    let std_error_s = var_z.max(0.0).sqrt();

    let diff_s = f_right - f_left;
    let t_statistic = if std_error_s > 0.0 {
        diff_s / std_error_s
    } else {
        0.0
    };
    let p_value = normal_two_sided_p(t_statistic);

    let density_left = f_left * inv_sx;
    let density_right = f_right * inv_sx;
    let diff = diff_s * inv_sx;
    let std_error = std_error_s * inv_sx;
    let bandwidth_left = bw_left * s_x;
    let bandwidth_right = bw_right * s_x;

    let test = HypothesisTest {
        test_name: "Cattaneo-Jansson-Ma (2020) RDD density manipulation test".to_owned(),
        statistic: t_statistic,
        p_value,
        df: None,
        alternative: Alternative::TwoSided,
        estimate: Some(diff),
        null_value: Some(0.0),
        conf_int: None,
    };

    Ok(RddDensityTestResult {
        density_left,
        density_right,
        diff,
        std_error,
        t_statistic,
        p_value,
        bandwidth_left,
        bandwidth_right,
        n_left,
        n_right,
        n_eff_left,
        n_eff_right,
        test,
    })
}

fn clamp_cjm_bandwidth(h_raw: f64, x_side_asc: &[f64], is_left: bool) -> f64 {
    let m = x_side_asc.len();
    let min_pts = 8usize.min(m);
    let min_h = if is_left {
        x_side_asc[m - min_pts].abs() * 1.05 + 1e-12
    } else {
        x_side_asc[min_pts - 1].abs() * 1.05 + 1e-12
    };
    let max_h = if is_left {
        x_side_asc[0].abs()
    } else {
        x_side_asc[m - 1].abs()
    };
    h_raw.clamp(min_h, max_h.max(min_h))
}

/// Fit restricted CJM Triangular-kernel local polynomial of order `order` (basis $[u, \dots, u^{\text{order}}]$,
/// imposing exact CDF continuity at the cutoff) to `(x_side, dy_side)` and return
/// `(f_hat, derivative_weights_w, n_eff)`.
fn cjm_restricted_cdf_slope(
    x_side: &[f64],
    dy_side: &[f64],
    h: f64,
    order: usize,
) -> SoResult<(f64, Vec<f64>, usize)> {
    let m = x_side.len();
    let d = order;
    let mut gamma = Mat::<f64>::zeros(d, d);
    let mut n_eff = 0usize;

    for &xi in x_side {
        let u = xi / h;
        let k_val = RddKernel::Triangular.eval(u);
        if k_val <= 0.0 {
            continue;
        }
        n_eff += 1;
        let mut pows = vec![0.0_f64; d];
        let mut up = u;
        for slot in &mut pows {
            *slot = up;
            up *= u;
        }
        for c in 0..d {
            for r in c..d {
                let prod = k_val * pows[r] * pows[c];
                gamma[(r, c)] += prod;
                if r != c {
                    gamma[(c, r)] += prod;
                }
            }
        }
    }
    if n_eff < d {
        return Err(SoError::InsufficientObservations {
            context: "rdd_density_test local polynomial window".to_owned(),
            required: d,
            actual: n_eff,
        });
    }
    symmetrize(&mut gamma)?;
    let gamma_inv = invert_symmetric(gamma.as_ref())?;
    // Slope w.r.t. x is (1 / h) * beta_1 where beta_1 = e_0' Gamma^{-1} U' W dF_n.
    let e0_ginv: Vec<f64> = (0..d).map(|j| gamma_inv[(0, j)] / h).collect();

    let mut weights = vec![0.0_f64; m];
    let mut f_hat = 0.0_f64;
    for (i, (&xi, &dyi)) in x_side.iter().zip(dy_side.iter()).enumerate() {
        let u = xi / h;
        let k_val = RddKernel::Triangular.eval(u);
        if k_val > 0.0 {
            let mut dot_p = 0.0_f64;
            let mut up = u;
            for &coef in &e0_ginv {
                dot_p += coef * up;
                up *= u;
            }
            let wi = k_val * dot_p;
            weights[i] = wi;
            f_hat += wi * dyi;
        }
    }

    Ok((f_hat, weights, n_eff))
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;

    use super::*;

    struct TextbookRddRef {
        tau_conv: f64,
        se_conv: f64,
        tau_bc: f64,
        se_robust: f64,
        n_left: usize,
        n_right: usize,
        n_eff_left: usize,
        n_eff_right: usize,
        fs_jump: Option<f64>,
        fs_se: Option<f64>,
    }

    /// Independent unpruned full-$N$ textbook CCT (2014) local-polynomial RDD reference
    /// (zero window pre-filtering, zero Hankel shortcut, brute-force $O(N^2)$ same-side
    /// nearest-neighbor variance across all observations).
    #[allow(
        clippy::too_many_arguments,
        reason = "standalone textbook test oracle taking full RDD problem specification"
    )]
    fn textbook_full_n_rdd_oracle(
        y: &[f64],
        running_var: &[f64],
        treatment_opt: Option<&[f64]>,
        cutoff: f64,
        h: f64,
        b: f64,
        p: usize,
        q: usize,
        kernel: RddKernel,
        nn_matches: usize,
    ) -> SoResult<TextbookRddRef> {
        let n = y.len();
        let mut left_all = Vec::new();
        let mut right_all = Vec::new();
        for (i, &r) in running_var.iter().enumerate() {
            let xc = r - cutoff;
            if xc < 0.0 {
                left_all.push((xc, i));
            } else {
                right_all.push((xc, i));
            }
        }
        let n_left = left_all.len();
        let n_right = right_all.len();

        let side_weights = |pts: &[(f64, usize)]| -> SoResult<(Vec<f64>, Vec<f64>, usize)> {
            let m = pts.len();
            let dp = p + 1;
            let dq = q + 1;
            let mut gp = Mat::<f64>::zeros(dp, dp);
            let mut tp = vec![0.0_f64; dp];
            let mut gq = Mat::<f64>::zeros(dq, dq);
            let mut n_eff_h = 0usize;
            for &(xc, _) in pts {
                let u = xc / h;
                let kh = kernel.eval(u);
                if kh > 0.0 {
                    n_eff_h += 1;
                    for r in 0..dp {
                        tp[r] += kh * u.powi((r + dp) as i32);
                        for c in 0..dp {
                            gp[(r, c)] += kh * u.powi((r + c) as i32);
                        }
                    }
                }
                let v = xc / b;
                let kb = kernel.eval(v);
                if kb > 0.0 {
                    for r in 0..dq {
                        for c in 0..dq {
                            gq[(r, c)] += kb * v.powi((r + c) as i32);
                        }
                    }
                }
            }
            let gp_inv = invert_symmetric(gp.as_ref())?;
            let gq_inv = invert_symmetric(gq.as_ref())?;
            let mut bias_load = 0.0_f64;
            for j in 0..dp {
                bias_load += gp_inv[(0, j)] * tp[j];
            }
            let rho = (h / b).powi((p + 1) as i32);
            let mut wc = vec![0.0_f64; m];
            let mut wbc = vec![0.0_f64; m];
            for (idx, &(xc, _)) in pts.iter().enumerate() {
                let u = xc / h;
                let kh = kernel.eval(u);
                let lc = if kh > 0.0 {
                    let mut s = 0.0_f64;
                    for j in 0..dp {
                        s += gp_inv[(0, j)] * u.powi(j as i32);
                    }
                    kh * s
                } else {
                    0.0
                };
                let v = xc / b;
                let kb = kernel.eval(v);
                let lb = if kb > 0.0 {
                    let mut s = 0.0_f64;
                    for j in 0..dq {
                        s += gq_inv[(p + 1, j)] * v.powi(j as i32);
                    }
                    rho * bias_load * kb * s
                } else {
                    0.0
                };
                wc[idx] = lc;
                wbc[idx] = lc - lb;
            }
            Ok((wc, wbc, n_eff_h))
        };

        let side_sigma2 = |pts: &[(f64, usize)], vals: &[f64]| -> SoResult<Vec<f64>> {
            let m = pts.len();
            if nn_matches > 0 && m > nn_matches {
                let j_cnt = nn_matches.min(m - 1);
                let factor = (j_cnt as f64) / ((j_cnt + 1) as f64);
                let mut out = vec![0.0_f64; m];
                for i in 0..m {
                    let xi = pts[i].0;
                    // Unpruned brute-force scan across ALL m same-side observations.
                    let mut cands: Vec<(f64, f64, usize, f64)> = Vec::with_capacity(m - 1);
                    for k in 0..m {
                        if k != i {
                            let xk = pts[k].0;
                            cands.push(((xk - xi).abs(), xk.abs(), pts[k].1, vals[k]));
                        }
                    }
                    cands.sort_by(|a, b| {
                        a.0.total_cmp(&b.0)
                            .then_with(|| a.1.total_cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                    });
                    let y_bar = cands.iter().take(j_cnt).map(|&(_, _, _, v)| v).sum::<f64>()
                        / (j_cnt as f64);
                    let diff = vals[i] - y_bar;
                    out[i] = factor * diff * diff;
                }
                Ok(out)
            } else {
                // Unpruned HC2 local polynomial residual variance.
                let active: Vec<usize> = (0..m)
                    .filter(|&i| kernel.eval(pts[i].0 / b) > 0.0)
                    .collect();
                let na = active.len();
                let d = p + 1;
                let mut xw = Mat::<f64>::zeros(na, d);
                let mut yw = vec![0.0_f64; na];
                for (r, &idx) in active.iter().enumerate() {
                    let u = pts[idx].0 / b;
                    let sw = kernel.eval(u).sqrt();
                    yw[r] = sw * vals[idx];
                    for c in 0..d {
                        xw[(r, c)] = sw * u.powi(c as i32);
                    }
                }
                let qr = ColPivQrSolver::factor(xw.as_ref(), None)?;
                let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&yw))?.as_ref());
                let hat = qr.hat_diag()?;
                let mut out = vec![0.0_f64; m];
                for (r, &idx) in active.iter().enumerate() {
                    let u = pts[idx].0 / b;
                    let mut pred = 0.0_f64;
                    for (c, &bc) in beta.iter().enumerate() {
                        pred += bc * u.powi(c as i32);
                    }
                    let e = vals[idx] - pred;
                    out[idx] = (e * e) / (1.0 - hat[r]).max(0.1);
                }
                Ok(out)
            }
        };

        let (wl_c, wl_bc, n_eff_left) = side_weights(&left_all)?;
        let (wr_c, wr_bc, n_eff_right) = side_weights(&right_all)?;
        let yl: Vec<f64> = left_all.iter().map(|&(_, i)| y[i]).collect();
        let yr: Vec<f64> = right_all.iter().map(|&(_, i)| y[i]).collect();
        let tau_y_c = dot(&wr_c, &yr)? - dot(&wl_c, &yl)?;
        let tau_y_bc = dot(&wr_bc, &yr)? - dot(&wl_bc, &yl)?;

        if let Some(d_arr) = treatment_opt {
            debug_assert_eq!(d_arr.len(), n);
            let dl: Vec<f64> = left_all.iter().map(|&(_, i)| d_arr[i]).collect();
            let dr: Vec<f64> = right_all.iter().map(|&(_, i)| d_arr[i]).collect();
            let tau_d_c = dot(&wr_c, &dr)? - dot(&wl_c, &dl)?;
            let tau_d_bc = dot(&wr_bc, &dr)? - dot(&wl_bc, &dl)?;
            let tau_c = tau_y_c / tau_d_c;
            let tau_bc = tau_c - ((tau_y_c - tau_y_bc) - tau_c * (tau_d_c - tau_d_bc)) / tau_d_c;
            let ul: Vec<f64> = yl
                .iter()
                .zip(dl.iter())
                .map(|(&yv, &dv)| yv - tau_c * dv)
                .collect();
            let ur: Vec<f64> = yr
                .iter()
                .zip(dr.iter())
                .map(|(&yv, &dv)| yv - tau_c * dv)
                .collect();
            let vu_l = side_sigma2(&left_all, &ul)?;
            let vu_r = side_sigma2(&right_all, &ur)?;
            let vd_l = side_sigma2(&left_all, &dl)?;
            let vd_r = side_sigma2(&right_all, &dr)?;
            let inv_td = 1.0 / tau_d_c.abs();
            let se_c =
                inv_td * weighted_l2_norm(&wl_c, &vu_l)?.hypot(weighted_l2_norm(&wr_c, &vu_r)?);
            let se_r =
                inv_td * weighted_l2_norm(&wl_bc, &vu_l)?.hypot(weighted_l2_norm(&wr_bc, &vu_r)?);
            let fs_se = weighted_l2_norm(&wl_c, &vd_l)?.hypot(weighted_l2_norm(&wr_c, &vd_r)?);
            Ok(TextbookRddRef {
                tau_conv: tau_c,
                se_conv: se_c,
                tau_bc,
                se_robust: se_r,
                n_left,
                n_right,
                n_eff_left,
                n_eff_right,
                fs_jump: Some(tau_d_c),
                fs_se: Some(fs_se),
            })
        } else {
            let vl = side_sigma2(&left_all, &yl)?;
            let vr = side_sigma2(&right_all, &yr)?;
            let se_c = weighted_l2_norm(&wl_c, &vl)?.hypot(weighted_l2_norm(&wr_c, &vr)?);
            let se_r = weighted_l2_norm(&wl_bc, &vl)?.hypot(weighted_l2_norm(&wr_bc, &vr)?);
            Ok(TextbookRddRef {
                tau_conv: tau_y_c,
                se_conv: se_c,
                tau_bc: tau_y_bc,
                se_robust: se_r,
                n_left,
                n_right,
                n_eff_left,
                n_eff_right,
                fs_jump: None,
                fs_se: None,
            })
        }
    }

    #[test]
    fn rdd_window_filter_hankel_and_two_pointer_match_unpruned_textbook_oracle() -> SoResult<()> {
        let mut rng = SoRng::seed(20_268);
        let n = 600usize;
        let cutoff = 0.25_f64;
        let mut r_var = Vec::with_capacity(n);
        let mut y_sharp = Vec::with_capacity(n);
        let mut d_fuzzy = Vec::with_capacity(n);
        let mut y_fuzzy = Vec::with_capacity(n);

        for _ in 0..n {
            let x = rng.uniform(-1.0, 1.0)?;
            let r = cutoff + x;
            let eps = 0.35 * rng.standard_normal();
            let smooth = 1.2 + 0.7 * x - 0.5 * x * x + 0.25 * x * x * x;
            let above = if x >= 0.0 { 1.0 } else { 0.0 };
            y_sharp.push(smooth + 2.3 * above + eps);
            let p_d = if x >= 0.0 { 0.75 } else { 0.2 };
            let di = if rng.next_f64() < p_d { 1.0 } else { 0.0 };
            d_fuzzy.push(di);
            y_fuzzy.push(smooth + 3.5 * di + eps);
            r_var.push(r);
        }

        // 1. Explicit (Some(h), Some(b)) across Sharp & Fuzzy, p in {1, 2}, all 3 kernels, nn in {0, 3, 5}.
        let h = 0.35_f64;
        let b = 0.55_f64;
        for kernel in [
            RddKernel::Triangular,
            RddKernel::Epanechnikov,
            RddKernel::Uniform,
        ] {
            for poly_order in [1usize, 2usize] {
                for nn_matches in [0usize, 3usize, 5usize] {
                    let cfg = RddConfig {
                        kernel,
                        poly_order,
                        bias_poly_order: Some(poly_order + 1),
                        bandwidth: Some(h),
                        bias_bandwidth: Some(b),
                        nn_matches,
                        alpha: 0.05,
                    };
                    let fit = RddModel::fit(&y_sharp, &r_var, None, cutoff, &cfg)?;
                    let oracle = textbook_full_n_rdd_oracle(
                        &y_sharp,
                        &r_var,
                        None,
                        cutoff,
                        fit.bandwidth,
                        fit.bias_bandwidth,
                        poly_order,
                        poly_order + 1,
                        kernel,
                        nn_matches,
                    )?;
                    assert_eq!(fit.n_left, oracle.n_left);
                    assert_eq!(fit.n_right, oracle.n_right);
                    assert_eq!(fit.n_eff_left, oracle.n_eff_left);
                    assert_eq!(fit.n_eff_right, oracle.n_eff_right);
                    assert!((fit.tau_conventional - oracle.tau_conv).abs() <= 1e-13);
                    assert!((fit.se_conventional - oracle.se_conv).abs() <= 1e-13);
                    assert!((fit.tau_bias_corrected - oracle.tau_bc).abs() <= 1e-13);
                    assert!((fit.se_robust - oracle.se_robust).abs() <= 1e-13);
                }
            }
        }

        // 2. Fuzzy RDD explicit (Some(h), Some(b)) & auto-bandwidth (None, None) vs unpruned oracle.
        for (bw, bbw, nn) in [
            (Some(h), Some(b), 3usize),
            (None, None, 3usize),
            (Some(h), Some(b), 0usize),
        ] {
            let cfg = RddConfig {
                bandwidth: bw,
                bias_bandwidth: bbw,
                nn_matches: nn,
                ..RddConfig::default()
            };
            let fit = RddModel::fit(&y_fuzzy, &r_var, Some(&d_fuzzy), cutoff, &cfg)?;
            let oracle = textbook_full_n_rdd_oracle(
                &y_fuzzy,
                &r_var,
                Some(&d_fuzzy),
                cutoff,
                fit.bandwidth,
                fit.bias_bandwidth,
                fit.poly_order,
                fit.bias_poly_order,
                fit.kernel,
                nn,
            )?;
            assert_eq!(fit.n_eff_left, oracle.n_eff_left);
            assert_eq!(fit.n_eff_right, oracle.n_eff_right);
            assert!((fit.tau_conventional - oracle.tau_conv).abs() <= 1e-12);
            assert!((fit.se_conventional - oracle.se_conv).abs() <= 1e-12);
            assert!((fit.tau_bias_corrected - oracle.tau_bc).abs() <= 1e-12);
            assert!((fit.se_robust - oracle.se_robust).abs() <= 1e-12);
            let Some(got_fs) = fit.first_stage_jump else {
                return Err(SoError::InvalidInput("missing first_stage_jump".to_owned()));
            };
            let Some(ref_fs) = oracle.fs_jump else {
                return Err(SoError::InvalidInput("missing oracle fs_jump".to_owned()));
            };
            let Some(got_fs_se) = fit.first_stage_se else {
                return Err(SoError::InvalidInput("missing first_stage_se".to_owned()));
            };
            let Some(ref_fs_se) = oracle.fs_se else {
                return Err(SoError::InvalidInput("missing oracle fs_se".to_owned()));
            };
            assert!((got_fs - ref_fs).abs() <= 1e-13);
            assert!((got_fs_se - ref_fs_se).abs() <= 1e-13);
        }

        // 3. Tiny explicit bandwidth forcing safeguard_bandwidth expansion (b_s > b_max_s fallback!).
        let tiny_cfg = RddConfig {
            bandwidth: Some(1e-4),
            bias_bandwidth: Some(2e-4),
            ..RddConfig::default()
        };
        let fit_tiny = RddModel::fit(&y_sharp, &r_var, None, cutoff, &tiny_cfg)?;
        assert!(fit_tiny.bias_bandwidth > 2e-4);
        let oracle_tiny = textbook_full_n_rdd_oracle(
            &y_sharp,
            &r_var,
            None,
            cutoff,
            fit_tiny.bandwidth,
            fit_tiny.bias_bandwidth,
            fit_tiny.poly_order,
            fit_tiny.bias_poly_order,
            fit_tiny.kernel,
            tiny_cfg.nn_matches,
        )?;
        assert!(
            (fit_tiny.tau_conventional - oracle_tiny.tau_conv).abs()
                <= 1e-12 * oracle_tiny.tau_conv.abs().max(1.0),
            "fit_tiny.tau_conv={:.16e}, oracle={:.16e}",
            fit_tiny.tau_conventional,
            oracle_tiny.tau_conv
        );
        assert!(
            (fit_tiny.se_robust - oracle_tiny.se_robust).abs()
                <= 1e-12 * oracle_tiny.se_robust.abs().max(1.0),
            "fit_tiny.se_robust={:.16e}, oracle={:.16e}, diff={:.3e}",
            fit_tiny.se_robust,
            oracle_tiny.se_robust,
            (fit_tiny.se_robust - oracle_tiny.se_robust).abs()
        );

        // 4. Boundary ties at |x| == h and immediately outside b_max (guard-buffer tie stability).
        let mut r_tied = r_var.clone();
        let mut y_tied = y_sharp.clone();
        for k in 0..4 {
            r_tied.push(cutoff + h);
            y_tied.push(4.0 + 0.1 * (k as f64));
            r_tied.push(cutoff + b + 0.01);
            y_tied.push(5.0 + 0.2 * (k as f64));
            r_tied.push(cutoff - b - 0.01);
            y_tied.push(1.0 + 0.15 * (k as f64));
        }
        let tie_cfg = RddConfig {
            bandwidth: Some(h),
            bias_bandwidth: Some(b),
            nn_matches: 3,
            ..RddConfig::default()
        };
        let fit_tie = RddModel::fit(&y_tied, &r_tied, None, cutoff, &tie_cfg)?;
        let oracle_tie = textbook_full_n_rdd_oracle(
            &y_tied,
            &r_tied,
            None,
            cutoff,
            fit_tie.bandwidth,
            fit_tie.bias_bandwidth,
            fit_tie.poly_order,
            fit_tie.bias_poly_order,
            fit_tie.kernel,
            tie_cfg.nn_matches,
        )?;
        assert_eq!(fit_tie.n_eff_left, oracle_tie.n_eff_left);
        assert_eq!(fit_tie.n_eff_right, oracle_tie.n_eff_right);
        assert!((fit_tie.tau_conventional - oracle_tie.tau_conv).abs() <= 1e-13);
        assert!((fit_tie.se_conventional - oracle_tie.se_conv).abs() <= 1e-13);
        assert!((fit_tie.tau_bias_corrected - oracle_tie.tau_bc).abs() <= 1e-13);
        assert!((fit_tie.se_robust - oracle_tie.se_robust).abs() <= 1e-13);

        Ok(())
    }

    #[test]
    fn rdd_shift_invariance_extreme_scales_and_negative_guards() -> SoResult<()> {
        let mut rng = SoRng::seed(20_269);
        let n = 400usize;
        // Non-equispaced dyadic-exact running variable & outcome (2^-28 grid, strictly coarser
        // than ulp(1e7) = 2^-29) so +1e7 shift is bit-exact in binary64 while avoiding
        // knife-edge equidistant NN ties that flip under non-dyadic decimal scaling (1e-140 / 1e140).
        let mut r_base = Vec::with_capacity(n);
        let mut y_base = Vec::with_capacity(n);
        let q28 = scale_by_pow2_exp(1.0, 28);
        for _ in 0..n {
            let x = rng.uniform(-1.0, 1.0)?;
            let x_q = (x * q28).round() / q28;
            let noise = rng.standard_normal() * 0.25;
            let above = if x_q >= 0.0 { 1.0 } else { 0.0 };
            let y_raw = 1.5 + 0.5 * x_q + 0.25 * x_q * x_q + 2.0 * above + noise;
            let y_q = (y_raw * q28).round() / q28;
            r_base.push(x_q);
            y_base.push(y_q);
        }

        let cfg = RddConfig {
            bandwidth: Some(0.4),
            bias_bandwidth: Some(0.6),
            ..RddConfig::default()
        };
        let base_fit = RddModel::fit(&y_base, &r_base, None, 0.0, &cfg)?;

        // 1. +1e7 shift on both running_var/cutoff AND y.
        let shift = 1.0e7_f64;
        let r_shifted: Vec<f64> = r_base.iter().map(|&v| v + shift).collect();
        let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        let sh_fit = RddModel::fit(&y_shifted, &r_shifted, None, shift, &cfg)?;
        assert_eq!(sh_fit.n_eff_left, base_fit.n_eff_left);
        assert_eq!(sh_fit.n_eff_right, base_fit.n_eff_right);
        assert!((sh_fit.tau_conventional - base_fit.tau_conventional).abs() <= 1e-12);
        assert!((sh_fit.tau_bias_corrected - base_fit.tau_bias_corrected).abs() <= 1e-12);
        assert!((sh_fit.se_conventional - base_fit.se_conventional).abs() <= 1e-12);
        assert!((sh_fit.se_robust - base_fit.se_robust).abs() <= 1e-12);

        // 2. Extreme scales: 1e-140 and 1e140 (plus exact power-of-two 2^-465 / 2^465 on an
        // equispaced tie-heavy grid) on both running_var (with scaled h, b) and y.
        for &sc in &[1e-140_f64, 1e140_f64] {
            let r_sc: Vec<f64> = r_base.iter().map(|&v| v * sc).collect();
            let y_sc: Vec<f64> = y_base.iter().map(|&v| v * sc).collect();
            let cfg_sc = RddConfig {
                bandwidth: Some(0.4 * sc),
                bias_bandwidth: Some(0.6 * sc),
                ..RddConfig::default()
            };
            let fit_sc = RddModel::fit(&y_sc, &r_sc, None, 0.0, &cfg_sc)?;
            let rel_tau = (fit_sc.tau_conventional - base_fit.tau_conventional * sc).abs()
                / (base_fit.tau_conventional * sc).abs();
            let rel_bc = (fit_sc.tau_bias_corrected - base_fit.tau_bias_corrected * sc).abs()
                / (base_fit.tau_bias_corrected * sc).abs();
            let rel_se = (fit_sc.se_robust - base_fit.se_robust * sc).abs()
                / (base_fit.se_robust * sc).abs();
            assert!(rel_tau <= 1e-12, "scale={sc:e} rel_tau={rel_tau:e}");
            assert!(rel_bc <= 1e-12, "scale={sc:e} rel_bc={rel_bc:e}");
            assert!(rel_se <= 1e-12, "scale={sc:e} rel_se={rel_se:e}");
        }

        // Exact power-of-two extreme scales preserve even equispaced equidistant NN ties.
        let r_grid: Vec<f64> = (0..n)
            .map(|i| ((-1.0 + 2.0 * ((i as f64) + 0.5) / (n as f64)) * 1024.0).round() / 1024.0)
            .collect();
        let grid_base = RddModel::fit(&y_base, &r_grid, None, 0.0, &cfg)?;
        for exp in [-465_i32, 465_i32] {
            let sc = scale_by_pow2_exp(1.0, exp);
            let r_sc: Vec<f64> = r_grid.iter().map(|&v| v * sc).collect();
            let y_sc: Vec<f64> = y_base.iter().map(|&v| v * sc).collect();
            let cfg_sc = RddConfig {
                bandwidth: Some(0.4 * sc),
                bias_bandwidth: Some(0.6 * sc),
                ..RddConfig::default()
            };
            let fit_sc = RddModel::fit(&y_sc, &r_sc, None, 0.0, &cfg_sc)?;
            let rel_se = (fit_sc.se_robust - grid_base.se_robust * sc).abs()
                / (grid_base.se_robust * sc).abs();
            assert!(rel_se <= 1e-12, "pow2 exp={exp} rel_se={rel_se:e}");
        }

        // 3. Negative guards: NaN/Inf in y, running_var, treatment, cutoff; constant running_var; zero first-stage jump.
        let mut bad_y = y_base.clone();
        bad_y[10] = f64::NAN;
        assert!(matches!(
            RddModel::fit(&bad_y, &r_base, None, 0.0, &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        let mut bad_r = r_base.clone();
        bad_r[10] = f64::INFINITY;
        assert!(matches!(
            RddModel::fit(&y_base, &bad_r, None, 0.0, &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        assert!(matches!(
            RddModel::fit(&y_base, &r_base, None, f64::NAN, &cfg),
            Err(SoError::NonFiniteInput { .. })
        ));
        let const_r = vec![0.0_f64; n];
        assert!(matches!(
            RddModel::fit(&y_base, &const_r, None, 0.0, &cfg),
            Err(SoError::InsufficientObservations { .. })
        ));
        let zero_jump_d = vec![1.0_f64; n];
        assert!(matches!(
            RddModel::fit(&y_base, &r_base, Some(&zero_jump_d), 0.0, &cfg),
            Err(SoError::SingularMatrix(_))
        ));

        Ok(())
    }
}
