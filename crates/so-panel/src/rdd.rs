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
use so_linalg::{ColPivQrSolver, Mat, col_ref_from_slice, col_to_vec, mat_mul, mat_vec_mul};

use crate::utils::{
    CoefTableInput, build_summary_table, exact_pow2_scale, invert_symmetric, normal_two_sided_p,
    quantile_type7, symmetrize, validate_alpha,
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

        let gp = mat_mul(gamma_inv.as_ref(), psi_mat.as_ref())?;
        let gpg = mat_mul(gp.as_ref(), gamma_inv.as_ref())?;
        let var_const = gpg[(0, 0)].max(1e-12);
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
        validate_finite_slice("y", y)?;
        validate_finite_slice("running_var", running_var)?;
        if let Some(d) = treatment_opt {
            if d.len() != n {
                return Err(SoError::DimensionMismatch {
                    context: "RddModel treatment".to_owned(),
                    expected: n,
                    actual: d.len(),
                });
            }
            validate_finite_slice("treatment", d)?;
        }

        // Partition centered running variable x_i = R_i - cutoff into left (x < 0) and right (x >= 0).
        let mut left_idx = Vec::new();
        let mut right_idx = Vec::new();
        let mut x_centered = Vec::with_capacity(n);
        for (i, &r) in running_var.iter().enumerate() {
            let xc = r - cutoff;
            x_centered.push(xc);
            if xc < 0.0 {
                left_idx.push(i);
            } else {
                right_idx.push(i);
            }
        }
        let n_left = left_idx.len();
        let n_right = right_idx.len();
        let min_side = q + 3;
        if n_left < min_side || n_right < min_side {
            return Err(SoError::InsufficientObservations {
                context: "RddModel observations per side of cutoff".to_owned(),
                required: min_side,
                actual: n_left.min(n_right),
            });
        }

        // Exact power-of-two equilibration of centered running variable, outcome, and fuzzy treatment.
        let nf_all = n as f64;
        let rms_x = (x_centered.iter().map(|&v| v * v).sum::<f64>() / nf_all).sqrt();
        if !rms_x.is_finite() || rms_x <= 0.0 {
            return Err(SoError::SingularMatrix(
                "RddModel: running variable has zero dispersion around cutoff".to_owned(),
            ));
        }
        let s_x = exact_pow2_scale(rms_x);
        let inv_sx = 1.0 / s_x;

        let mean_y = y.iter().sum::<f64>() / nf_all;
        let sd_y =
            (y.iter().map(|&v| (v - mean_y).powi(2)).sum::<f64>() / (nf_all - 1.0).max(1.0)).sqrt();
        let max_abs_y = y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let s_y = if sd_y.is_finite() && sd_y > 0.0 {
            exact_pow2_scale(sd_y)
        } else if max_abs_y.is_finite() && max_abs_y > 0.0 {
            exact_pow2_scale(max_abs_y)
        } else {
            1.0
        };
        let inv_sy = 1.0 / s_y;

        let x_centered_s: Vec<f64> = x_centered.iter().map(|&v| v * inv_sx).collect();

        // Sort each side by distance |x| from cutoff for clean bandwidth safeguarding & NN matching.
        left_idx.sort_by(|&a, &b| x_centered_s[b].total_cmp(&x_centered_s[a]));
        right_idx.sort_by(|&a, &b| x_centered_s[a].total_cmp(&x_centered_s[b]));

        let x_left: Vec<f64> = left_idx.iter().map(|&i| x_centered_s[i]).collect();
        let y_left: Vec<f64> = left_idx.iter().map(|&i| y[i] * inv_sy).collect();
        let x_right: Vec<f64> = right_idx.iter().map(|&i| x_centered_s[i]).collect();
        let y_right: Vec<f64> = right_idx.iter().map(|&i| y[i] * inv_sy).collect();

        // Bandwidth selection in equilibrated coordinates (MSE-optimal CCT/IK when None).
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
            (Some(h), Some(b)) => (h * inv_sx, b * inv_sx),
            (Some(h), None) => {
                let h_s = h * inv_sx;
                let (_, b_auto) = select_mse_bandwidths(&bw_data)?;
                (h_s, b_auto.max(h_s))
            }
            (None, Some(b)) => {
                let (h_auto, _) = select_mse_bandwidths(&bw_data)?;
                (h_auto, b * inv_sx)
            }
            (None, None) => select_mse_bandwidths(&bw_data)?,
        };

        let h_s = safeguard_bandwidth(h_raw, &x_left, &x_right, p + 3);
        let b_s = safeguard_bandwidth(b_raw.max(h_s), &x_left, &x_right, q + 3);
        let h = h_s * s_x;
        let b = b_s * s_x;

        // Compute linear smoother weights (l_conv, l_bc) on left and right sides in normalized coordinates.
        let smoother_l = build_side_smoother(&x_left, h_s, b_s, p, q, config.kernel)?;
        let smoother_r = build_side_smoother(&x_right, h_s, b_s, p, q, config.kernel)?;

        let mu_l_conv = dot_slice(&smoother_l.w_conv, &y_left);
        let mu_r_conv = dot_slice(&smoother_r.w_conv, &y_right);
        let mu_l_bc = dot_slice(&smoother_l.w_bc, &y_left);
        let mu_r_bc = dot_slice(&smoother_r.w_bc, &y_right);

        let tau_y_conv = mu_r_conv - mu_l_conv;
        let tau_y_bc = mu_r_bc - mu_l_bc;

        let z_crit = Normal::standard().ppf(1.0 - 0.5 * config.alpha);
        let level = 1.0 - config.alpha;

        if let Some(d) = treatment_opt {
            let mean_d = d.iter().sum::<f64>() / nf_all;
            let sd_d = (d.iter().map(|&v| (v - mean_d).powi(2)).sum::<f64>()
                / (nf_all - 1.0).max(1.0))
            .sqrt();
            let max_abs_d = d.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let s_d = if sd_d.is_finite() && sd_d > 0.0 {
                exact_pow2_scale(sd_d)
            } else if max_abs_d.is_finite() && max_abs_d > 0.0 {
                exact_pow2_scale(max_abs_d)
            } else {
                1.0
            };
            let inv_sd = 1.0 / s_d;

            // Fuzzy RDD: local 2SLS ratio tau = tau_Y / tau_D with CCT Delta-method bias correction & variance.
            let d_left: Vec<f64> = left_idx.iter().map(|&i| d[i] * inv_sd).collect();
            let d_right: Vec<f64> = right_idx.iter().map(|&i| d[i] * inv_sd).collect();

            let d_l_conv = dot_slice(&smoother_l.w_conv, &d_left);
            let d_r_conv = dot_slice(&smoother_r.w_conv, &d_right);
            let d_l_bc = dot_slice(&smoother_l.w_bc, &d_left);
            let d_r_bc = dot_slice(&smoother_r.w_bc, &d_right);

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
            let u_left: Vec<f64> = y_left
                .iter()
                .zip(d_left.iter())
                .map(|(&yi, &di)| yi - tau_conv_s * di)
                .collect();
            let u_right: Vec<f64> = y_right
                .iter()
                .zip(d_right.iter())
                .map(|(&yi, &di)| yi - tau_conv_s * di)
                .collect();

            let var_u_l =
                estimate_side_sigma2(&x_left, &u_left, config.nn_matches, b_s, p, config.kernel)?;
            let var_u_r =
                estimate_side_sigma2(&x_right, &u_right, config.nn_matches, b_s, p, config.kernel)?;
            let var_d_l =
                estimate_side_sigma2(&x_left, &d_left, config.nn_matches, b_s, p, config.kernel)?;
            let var_d_r =
                estimate_side_sigma2(&x_right, &d_right, config.nn_matches, b_s, p, config.kernel)?;

            let inv_td2 = 1.0 / (tau_d_conv * tau_d_conv);
            let se_conv_s = (inv_td2
                * (weighted_sq_sum(&smoother_l.w_conv, &var_u_l)
                    + weighted_sq_sum(&smoother_r.w_conv, &var_u_r)))
            .max(0.0)
            .sqrt();
            let se_robust_s = (inv_td2
                * (weighted_sq_sum(&smoother_l.w_bc, &var_u_l)
                    + weighted_sq_sum(&smoother_r.w_bc, &var_u_r)))
            .max(0.0)
            .sqrt();
            let fs_se_s = (weighted_sq_sum(&smoother_l.w_conv, &var_d_l)
                + weighted_sq_sum(&smoother_r.w_conv, &var_d_r))
            .max(0.0)
            .sqrt();
            let fs_z = if fs_se_s > 0.0 {
                tau_d_conv / fs_se_s
            } else {
                0.0
            };

            let s_tau = s_y / s_d;
            let tau_conv = tau_conv_s * s_tau;
            let tau_bc = tau_bc_s * s_tau;
            let se_conv = se_conv_s * s_tau;
            let se_robust = se_robust_s * s_tau;
            let fs_jump = tau_d_conv * s_d;
            let fs_se = fs_se_s * s_d;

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
            let var_l =
                estimate_side_sigma2(&x_left, &y_left, config.nn_matches, b_s, p, config.kernel)?;
            let var_r =
                estimate_side_sigma2(&x_right, &y_right, config.nn_matches, b_s, p, config.kernel)?;

            let se_conv_s = (weighted_sq_sum(&smoother_l.w_conv, &var_l)
                + weighted_sq_sum(&smoother_r.w_conv, &var_r))
            .max(0.0)
            .sqrt();
            let se_robust_s = (weighted_sq_sum(&smoother_l.w_bc, &var_l)
                + weighted_sq_sum(&smoother_r.w_bc, &var_r))
            .max(0.0)
            .sqrt();

            let tau_conv = tau_y_conv * s_y;
            let tau_bc = tau_y_bc * s_y;
            let se_conv = se_conv_s * s_y;
            let se_robust = se_robust_s * s_y;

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
}

/// Construct exact normalized-coordinate linear smoother weights for conventional ($\ell^{\text{conv}}$)
/// and CCT (2014) bias-corrected ($\ell^{\text{bc}}$) boundary estimators on one side of the cutoff.
fn build_side_smoother(
    x_side: &[f64],
    h: f64,
    b: f64,
    p: usize,
    q: usize,
    kernel: RddKernel,
) -> SoResult<SideSmoother> {
    let m = x_side.len();
    let dp = p + 1;
    let dq = q + 1;

    let mut gamma_p = Mat::<f64>::zeros(dp, dp);
    let mut theta_p = vec![0.0_f64; dp];
    let mut n_eff_h = 0usize;
    let mut distinct_h = Vec::new();

    for &xi in x_side {
        let u = xi / h;
        let k_val = kernel.eval(u);
        if k_val <= 0.0 {
            continue;
        }
        n_eff_h += 1;
        if distinct_h.last().is_none_or(|&prev: &f64| prev != xi) {
            distinct_h.push(xi);
        }
        let mut pows = vec![1.0_f64; dp + 1];
        for k in 1..=dp {
            pows[k] = pows[k - 1] * u;
        }
        for c in 0..dp {
            theta_p[c] += k_val * pows[c] * pows[dp];
            for r in c..dp {
                let prod = k_val * pows[r] * pows[c];
                gamma_p[(r, c)] += prod;
                if r != c {
                    gamma_p[(c, r)] += prod;
                }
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
    if distinct_h.len() < dp {
        return Err(SoError::SingularMatrix(format!(
            "RDD main bandwidth contains only {} distinct support point(s) for polynomial order {p} (need >= {dp})",
            distinct_h.len()
        )));
    }
    symmetrize(&mut gamma_p);
    let gamma_p_inv = invert_symmetric(gamma_p.as_ref())?;

    // Row 0 of gamma_p_inv: e_0' Gamma_p^{-1}.
    let e0_gp_inv: Vec<f64> = (0..dp).map(|j| gamma_p_inv[(0, j)]).collect();
    let bias_loading = dot_slice(&e0_gp_inv, &theta_p);

    // Pilot order-q Gram matrix Gamma_q on bandwidth b.
    let mut gamma_q = Mat::<f64>::zeros(dq, dq);
    let mut n_eff_b = 0usize;
    let mut distinct_b = Vec::new();
    for &xi in x_side {
        let v = xi / b;
        let k_val = kernel.eval(v);
        if k_val <= 0.0 {
            continue;
        }
        n_eff_b += 1;
        if distinct_b.last().is_none_or(|&prev: &f64| prev != xi) {
            distinct_b.push(xi);
        }
        let mut pows = vec![1.0_f64; dq];
        for k in 1..dq {
            pows[k] = pows[k - 1] * v;
        }
        for c in 0..dq {
            for r in c..dq {
                let prod = k_val * pows[r] * pows[c];
                gamma_q[(r, c)] += prod;
                if r != c {
                    gamma_q[(c, r)] += prod;
                }
            }
        }
    }
    if n_eff_b < dq {
        return Err(SoError::InsufficientObservations {
            context: "RDD bias bandwidth effective observations".to_owned(),
            required: dq,
            actual: n_eff_b,
        });
    }
    if distinct_b.len() < dq {
        return Err(SoError::SingularMatrix(format!(
            "RDD bias bandwidth contains only {} distinct support point(s) for bias polynomial order {q} (need >= {dq})",
            distinct_b.len()
        )));
    }
    symmetrize(&mut gamma_q);
    let gamma_q_inv = invert_symmetric(gamma_q.as_ref())?;

    // Row (p + 1) of gamma_q_inv extracts beta_{q, p+1} = b^{p+1} m^{(p+1)}(c) / (p+1)!.
    let ep1_gq_inv: Vec<f64> = (0..dq).map(|j| gamma_q_inv[(p + 1, j)]).collect();
    let rho_pow = (h / b).powi((p + 1) as i32);

    let mut w_conv = vec![0.0_f64; m];
    let mut w_bc = vec![0.0_f64; m];
    for (i, &xi) in x_side.iter().enumerate() {
        let u = xi / h;
        let kh = kernel.eval(u);
        let l_c = if kh > 0.0 {
            let mut dot_p = 0.0_f64;
            let mut u_pow = 1.0_f64;
            for &coef in &e0_gp_inv {
                dot_p += coef * u_pow;
                u_pow *= u;
            }
            kh * dot_p
        } else {
            0.0
        };

        let v = xi / b;
        let kb = kernel.eval(v);
        let l_bias = if kb > 0.0 {
            let mut dot_q = 0.0_f64;
            let mut v_pow = 1.0_f64;
            for &coef in &ep1_gq_inv {
                dot_q += coef * v_pow;
                v_pow *= v;
            }
            rho_pow * bias_loading * kb * dot_q
        } else {
            0.0
        };

        w_conv[i] = l_c;
        w_bc[i] = l_c - l_bias;
    }

    Ok(SideSmoother {
        w_conv,
        w_bc,
        n_eff_h,
    })
}

/// CCT (2014) same-side nearest-neighbor conditional variance estimator $\hat{\sigma}_i^2$
/// (or HC2 local polynomial residual variance when `nn_matches == 0`).
fn estimate_side_sigma2(
    x_sorted_by_abs: &[f64],
    y_sorted_by_abs: &[f64],
    nn_matches: usize,
    bandwidth: f64,
    poly_order: usize,
    kernel: RddKernel,
) -> SoResult<Vec<f64>> {
    let m = x_sorted_by_abs.len();
    if nn_matches > 0 && m > nn_matches {
        // Because x_sorted_by_abs is monotonic in |x| on one side of 0, it is already sorted in x
        // (descending on left, ascending on right); nearest neighbors lie in [i - J, i + J].
        let j_cnt = nn_matches.min(m - 1);
        let factor = (j_cnt as f64) / ((j_cnt + 1) as f64);
        let mut out = vec![0.0_f64; m];
        for i in 0..m {
            let xi = x_sorted_by_abs[i];
            let lo = i.saturating_sub(j_cnt);
            let hi = (i + j_cnt).min(m - 1);
            let mut cands: Vec<(f64, f64)> = Vec::with_capacity(hi - lo + 1);
            for k in lo..=hi {
                if k != i {
                    cands.push(((x_sorted_by_abs[k] - xi).abs(), y_sorted_by_abs[k]));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            let y_bar = cands.iter().take(j_cnt).map(|&(_, yv)| yv).sum::<f64>() / (j_cnt as f64);
            let diff = y_sorted_by_abs[i] - y_bar;
            out[i] = factor * diff * diff;
        }
        return Ok(out);
    }

    // Fallback: HC2 local polynomial residual variance within `bandwidth`.
    let active: Vec<usize> = (0..m)
        .filter(|&i| kernel.eval(x_sorted_by_abs[i] / bandwidth) > 0.0)
        .collect();
    let na = active.len();
    let d = poly_order + 1;
    if na <= d {
        let mean_y = y_sorted_by_abs.iter().sum::<f64>() / (m as f64);
        let var = y_sorted_by_abs
            .iter()
            .map(|&v| (v - mean_y).powi(2))
            .sum::<f64>()
            / ((m.saturating_sub(1)).max(1) as f64);
        return Ok(vec![var; m]);
    }
    let mut xw = Mat::<f64>::zeros(na, d);
    let mut yw = vec![0.0_f64; na];
    for (r, &idx) in active.iter().enumerate() {
        let u = x_sorted_by_abs[idx] / bandwidth;
        let sw = kernel.eval(u).sqrt();
        yw[r] = sw * y_sorted_by_abs[idx];
        let mut up = 1.0_f64;
        for c in 0..d {
            xw[(r, c)] = sw * up;
            up *= u;
        }
    }
    let qr = ColPivQrSolver::factor(xw.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&yw))?.as_ref());
    let hat = qr.hat_diag()?;
    let mut out = vec![0.0_f64; m];
    for (r, &idx) in active.iter().enumerate() {
        let u = x_sorted_by_abs[idx] / bandwidth;
        let mut pred = 0.0_f64;
        let mut up = 1.0_f64;
        for &bj in &beta {
            pred += bj * up;
            up *= u;
        }
        let e = y_sorted_by_abs[idx] - pred;
        let denom = (1.0 - hat[r]).max(0.1);
        out[idx] = (e * e) / denom;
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

fn pilot_side_variance(x_side: &[f64], y_side: &[f64], h: f64, p: usize) -> SoResult<f64> {
    let idxs: Vec<usize> = (0..x_side.len())
        .filter(|&i| x_side[i].abs() <= h)
        .collect();
    let m = idxs.len();
    let d = p + 1;
    if m <= d {
        let mean = y_side.iter().sum::<f64>() / (y_side.len() as f64);
        let var = y_side.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
            / ((y_side.len().saturating_sub(1)).max(1) as f64);
        return Ok(var.max(1e-12));
    }
    let mut x_mat = Mat::<f64>::zeros(m, d);
    let mut y_vec = Vec::with_capacity(m);
    for (r, &idx) in idxs.iter().enumerate() {
        let u = x_side[idx] / h;
        let mut up = 1.0_f64;
        for c in 0..d {
            x_mat[(r, c)] = up;
            up *= u;
        }
        y_vec.push(y_side[idx]);
    }
    let qr = ColPivQrSolver::factor(x_mat.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_vec))?.as_ref());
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
    let idxs: Vec<usize> = (0..x_side.len())
        .filter(|&i| x_side[i].abs() <= h)
        .collect();
    let m = idxs.len();
    let d = poly_order + 1;
    if m < d {
        return Ok((0.0, m));
    }
    let mut x_mat = Mat::<f64>::zeros(m, d);
    let mut y_vec = Vec::with_capacity(m);
    for (r, &idx) in idxs.iter().enumerate() {
        let u = x_side[idx] / h;
        let mut up = 1.0_f64;
        for c in 0..d {
            x_mat[(r, c)] = up;
            up *= u;
        }
        y_vec.push(y_side[idx]);
    }
    let qr = ColPivQrSolver::factor(x_mat.as_ref(), None)?;
    let beta = col_to_vec(qr.solve_ls(col_ref_from_slice(&y_vec))?.as_ref());
    // beta[k] is m^{(k)}(0) * h^k / k! => m^{(k)}(0) = k! * beta[k] / h^k.
    let deriv = factorial(deriv_order) * beta[deriv_order] / h.powi(deriv_order as i32);
    Ok((deriv, m))
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn weighted_sq_sum(w: &[f64], sigma2: &[f64]) -> f64 {
    w.iter()
        .zip(sigma2.iter())
        .map(|(&wi, &s2)| wi * wi * s2)
        .sum()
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
    let rms_x = (xs_raw.iter().map(|&v| v * v).sum::<f64>() / nf).sqrt();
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
    symmetrize(&mut gamma);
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
