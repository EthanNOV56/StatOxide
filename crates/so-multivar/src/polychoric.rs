//! Polychoric, tetrachoric, and polyserial correlation estimation with exact joint
//! asymptotic covariance $\hat{\Gamma}$ (Olsson 1979; Muthén & Satorra 1995; Genz 2004).
//!
//! - [`bivariate_normal_cdf`]: High-accuracy standard bivariate normal CDF $\Phi_2(h, k; \rho)$
//!   combining Owen's $T$ function (`so_special::owens_t`) for $|\rho| < 0.925$ with Genz's
//!   singularity-free trigonometric Gauss–Legendre quadrature for $|\rho| \ge 0.925$ ($< 10^{-14}$
//!   accuracy across all $(h, k, \rho)$).
//! - [`polychoric_corr`], [`tetrachoric_corr`], [`polyserial_corr`], [`polychoric_matrix`]:
//!   Two-step Olsson (1979) MLE using `bivariate_normal_cdf` primary rectangle evaluation (with
//!   32-point conditional Gauss–Legendre fallback only in extreme narrow tails $p_1 - p_0 < 10^{-3}$),
//!   closed-form Plackett partial derivatives, optional `zero_add` applied strictly to $2 \times 2$
//!   tables containing a zero cell, and exact casewise-influence asymptotic covariance $\hat{\Gamma}$.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_non_empty};
use so_linalg::{Mat, MatRef, gram_xtx, mat_scal_in_place, validate_finite_mat};
use so_optim::{brent_min, brent_root};
use so_special::{
    NeumaierSum, gauss_legendre_nodes_weights, norm_cdf, norm_pdf, norm_ppf, norm_sf, owens_t,
};

use crate::utils::{serde_mat, symmetrize};

/// Exact $\frac{1}{2\pi}$.
const INV_TWO_PI: f64 = 0.5 / PI;

/// Result of bivariate polychoric or tetrachoric correlation estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolychoricResult {
    /// Estimated latent Pearson correlation $\hat{\rho} \in (-1, 1)$.
    pub rho: f64,
    /// Asymptotic standard error of $\hat{\rho}$ accounting for two-step threshold estimation.
    pub std_error: f64,
    /// Estimated interior thresholds $\hat{\tau}_x$ for the first ordinal variable ($K_x - 1$).
    pub thresholds_x: Vec<f64>,
    /// Estimated interior thresholds $\hat{\tau}_y$ for the second ordinal variable ($K_y - 1$).
    pub thresholds_y: Vec<f64>,
    /// Maximized multinomial log-likelihood.
    pub log_likelihood: f64,
    /// Number of observations $N$.
    pub n_obs: usize,
}

/// Result of polyserial correlation estimation between a continuous and an ordinal variable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolyserialResult {
    /// Estimated latent correlation $\hat{\rho} \in (-1, 1)$.
    pub rho: f64,
    /// Asymptotic standard error of $\hat{\rho}$.
    pub std_error: f64,
    /// Estimated interior thresholds $\hat{\tau}_y$ for the ordinal variable ($K_y - 1$).
    pub thresholds: Vec<f64>,
    /// Maximized conditional log-likelihood.
    pub log_likelihood: f64,
    /// Number of observations $N$.
    pub n_obs: usize,
}

/// Result of multivariate polychoric correlation matrix estimation with exact joint
/// asymptotic covariance matrix $\hat{\Gamma}$ (Olsson 1979; Muthén & Satorra 1995).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolychoricMatrixResult {
    /// Pairwise polychoric correlation matrix $\hat{R}$ ($p \times p$, unit diagonal).
    #[serde(with = "serde_mat")]
    pub corr: Mat<f64>,
    /// Interior thresholds $\hat{\tau}_j$ for each ordinal variable $j = 0, \dots, p - 1$.
    pub thresholds: Vec<Vec<f64>>,
    /// Number of observed categories $K_j$ per variable $j$.
    pub n_categories: Vec<usize>,
    /// Joint asymptotic covariance matrix $\hat{\Gamma}$ of $\sqrt{N}\[\hat{\tau}; \hat{\rho}\]$
    /// ($M \times M$, where $M = \sum_j (K_j - 1) + p(p - 1)/2$).
    #[serde(with = "serde_mat")]
    pub gamma: Mat<f64>,
    /// Correlation-only sub-block $\hat{\Gamma}_{\rho\rho}$ in strictly lower-triangular
    /// column-major order $(i > j)$ of size $p^\circ \times p^\circ$ ($p^\circ = p(p - 1)/2$).
    #[serde(with = "serde_mat")]
    pub gamma_corr: Mat<f64>,
    /// Number of observations $N$.
    pub n_obs: usize,
}

/// Cancellation-free 1D standard normal interval probability $\Phi(b) - \Phi(a)$ for $a \le b$.
#[inline]
pub(crate) fn normal_slice_prob(a: f64, b: f64) -> f64 {
    if a >= b {
        return 0.0;
    }
    if a == f64::NEG_INFINITY {
        return if b == f64::INFINITY { 1.0 } else { norm_cdf(b) };
    }
    if b == f64::INFINITY {
        return norm_sf(a);
    }
    if a <= 0.0 && b >= 0.0 {
        (norm_cdf(b) - norm_cdf(a)).max(0.0)
    } else if a > 0.0 {
        (norm_sf(a) - norm_sf(b)).max(0.0)
    } else {
        (norm_cdf(b) - norm_cdf(a)).max(0.0)
    }
}

/// Integrate a high-$|\rho|$ trigonometric Plackett integrand over `[0, theta_max]` using
/// 32-point Gauss–Legendre across multi-scale knee breakpoints around `delta = |h ∓ k|`.
fn integrate_high_rho_panels<F: Fn(f64) -> f64>(
    f: F,
    theta_max: f64,
    delta: f64,
    nodes: &[f64],
    weights: &[f64],
) -> f64 {
    let mut knots = [0.0_f64; 7];
    let mut n_knots = 1usize;
    knots[0] = 0.0;
    if delta > 0.0 {
        for &mult in &[0.1, 0.25, 0.5, 1.5, 4.0] {
            let bp = mult * delta;
            if bp > 1e-12 && bp < theta_max - 1e-12 {
                knots[n_knots] = bp;
                n_knots += 1;
            }
        }
    }
    knots[n_knots] = theta_max;
    n_knots += 1;

    let mut total = NeumaierSum::new();
    for pair in knots[..n_knots].windows(2) {
        total.add(gl20_integrate(&f, pair[0], pair[1], nodes, weights));
    }
    total.sum()
}
/// Integrate a smooth function over `[a, b]` using Gauss–Legendre quadrature.
#[inline]
fn gl20_integrate<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, nodes: &[f64], weights: &[f64]) -> f64 {
    if b <= a {
        return 0.0;
    }
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0_f64;
    for (&x, &w) in nodes.iter().zip(weights.iter()) {
        sum += w * f(mid + half * x);
    }
    half * sum
}

/// High-accuracy standard bivariate normal CDF $\Phi_2(h, k; \rho) = P(X \le h, Y \le k)$
/// for $(X, Y) \sim \mathcal{N}_2(0, 0, 1, 1, \rho)$ (Genz 2004 / Patefield–Tandy).
///
/// Uses Owen's $T$ function (`so_special::owens_t`) for $|\rho| < 0.925$ and Genz's
/// singularity-free trigonometric Gauss–Legendre quadrature for $|\rho| \ge 0.925$,
/// achieving $< 10^{-14}$ absolute accuracy across all $(h, k, \rho)$.
#[must_use]
pub fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> f64 {
    if h.is_nan() || k.is_nan() || rho.is_nan() || rho.abs() > 1.0 {
        return f64::NAN;
    }
    if h == f64::NEG_INFINITY || k == f64::NEG_INFINITY {
        return 0.0;
    }
    if h == f64::INFINITY {
        return norm_cdf(k);
    }
    if k == f64::INFINITY {
        return norm_cdf(h);
    }
    if rho == 0.0 {
        return norm_cdf(h) * norm_cdf(k);
    }
    if rho >= 1.0 {
        return norm_cdf(h.min(k));
    }
    if rho <= -1.0 {
        return (norm_cdf(h) + norm_cdf(k) - 1.0).max(0.0);
    }
    if h == 0.0 && k == 0.0 {
        return (0.25 + rho.asin() * INV_TWO_PI).clamp(0.0, 1.0);
    }

    // High-|rho| regime (|rho| >= 0.925): singularity-free trigonometric Plackett integral
    // with multi-scale 32-point Gauss–Legendre panels resolving the essential-singularity knee
    // around delta = |h -/+ k| to < 1e-15 everywhere.
    if rho.abs() >= 0.925 {
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(32);
        if rho > 0.0 {
            let theta_max = rho.acos();
            let d = h - k;
            let d2 = d * d;
            let hk = h * k;
            let integrand = |theta: f64| -> f64 {
                let s = theta.sin();
                let c = (0.5 * theta).cos();
                let exp_arg = if d2 == 0.0 {
                    -hk / (2.0 * c * c)
                } else if s == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -(0.5 * d2 / (s * s) + hk / (2.0 * c * c))
                };
                if exp_arg < -745.0 { 0.0 } else { exp_arg.exp() }
            };
            let integral = integrate_high_rho_panels(integrand, theta_max, d.abs(), &gl_x, &gl_w);
            let base = norm_cdf(h.min(k));
            return (base - INV_TWO_PI * integral).clamp(0.0, 1.0);
        } else {
            let theta_max = (-rho).acos();
            let s_hk = h + k;
            let s2 = s_hk * s_hk;
            let hk = h * k;
            let integrand = |theta: f64| -> f64 {
                let s = theta.sin();
                let c = (0.5 * theta).cos();
                let exp_arg = if s2 == 0.0 {
                    hk / (2.0 * c * c)
                } else if s == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -(0.5 * s2 / (s * s) - hk / (2.0 * c * c))
                };
                if exp_arg < -745.0 { 0.0 } else { exp_arg.exp() }
            };
            let integral =
                integrate_high_rho_panels(integrand, theta_max, s_hk.abs(), &gl_x, &gl_w);
            let base = (norm_cdf(h) + norm_cdf(k) - 1.0).max(0.0);
            return (base + INV_TWO_PI * integral).clamp(0.0, 1.0);
        }
    }

    // Interior |rho| < 0.925: exact Owen's T formula (Patefield & Tandy 2000).
    // For extreme negative tail (h < -4 and k < -4), evaluate directly via Plackett integral
    // on [0, asin(rho)] so small positive probabilities never cancel against 0.5*(Phi(h)+Phi(k)).
    if h < -4.0 && k < -4.0 {
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(20);
        let base = norm_cdf(h) * norm_cdf(k);
        let asin_r = rho.asin();
        let integrand = |t: f64| -> f64 {
            let st = t.sin();
            let ct = t.cos();
            let arg = -(h * h - 2.0 * st * h * k + k * k) / (2.0 * ct * ct);
            if arg < -745.0 { 0.0 } else { arg.exp() }
        };
        let delta = if asin_r >= 0.0 {
            INV_TWO_PI * gl20_integrate(integrand, 0.0, asin_r, &gl_x, &gl_w)
        } else {
            -INV_TWO_PI * gl20_integrate(integrand, asin_r, 0.0, &gl_x, &gl_w)
        };
        return (base + delta).clamp(0.0, 1.0);
    }

    let s = (1.0 - rho * rho).sqrt();
    let t_h = if h == 0.0 {
        if k > 0.0 {
            0.25
        } else if k < 0.0 {
            -0.25
        } else {
            0.0
        }
    } else {
        owens_t(h, (k - rho * h) / (h * s))
    };
    let t_k = if k == 0.0 {
        if h > 0.0 {
            0.25
        } else if h < 0.0 {
            -0.25
        } else {
            0.0
        }
    } else {
        owens_t(k, (h - rho * k) / (k * s))
    };
    let delta = if h * k > 0.0 || (h * k == 0.0 && h + k >= 0.0) {
        0.0
    } else {
        0.5
    };
    (0.5 * (norm_cdf(h) + norm_cdf(k)) - t_h - t_k - delta).clamp(0.0, 1.0)
}

/// Standard bivariate normal density $\phi_2(h, k; \rho)$ (returns `0.0` if $|h| = \infty$ or $|k| = \infty$).
#[inline]
fn bivariate_normal_pdf(h: f64, k: f64, rho: f64) -> f64 {
    if !h.is_finite() || !k.is_finite() {
        return 0.0;
    }
    let omr2 = 1.0 - rho * rho;
    if omr2 <= 0.0 {
        return 0.0;
    }
    let arg = -(h * h - 2.0 * rho * h * k + k * k) / (2.0 * omr2);
    if arg < -745.0 {
        return 0.0;
    }
    (INV_TWO_PI / omr2.sqrt()) * arg.exp()
}

/// Evaluate rectangle probability $\pi_{ab}(\rho) = P(\tau_{x,a} \le X \le \tau_{x,a+1}, \tau_{y,b} \le Y \le \tau_{y,b+1})$.
///
/// Uses Genz/Patefield–Tandy `bivariate_normal_cdf` primarily so wide marginal cells retain
/// full precision even as $|\rho| \to 1$, falling back to 32-point conditional Gauss–Legendre
/// integration only in narrow tails where $\min(\Delta p_x, \Delta p_y) < 10^{-3}$.
#[allow(
    clippy::too_many_arguments,
    reason = "internal cell-probability kernel receiving cached threshold and quadrature slices"
)]
fn cell_prob(
    ax: f64,
    bx: f64,
    ay: f64,
    by: f64,
    px0: f64,
    px1: f64,
    py0: f64,
    py1: f64,
    rho: f64,
    gl32_x: &[f64],
    gl32_w: &[f64],
) -> f64 {
    let dpx = px1 - px0;
    let dpy = py1 - py0;
    if dpx <= 0.0 || dpy <= 0.0 {
        return 0.0;
    }
    if dpx.min(dpy) >= 1e-3 {
        let p = bivariate_normal_cdf(bx, by, rho)
            - bivariate_normal_cdf(ax, by, rho)
            - bivariate_normal_cdf(bx, ay, rho)
            + bivariate_normal_cdf(ax, ay, rho);
        return p.clamp(0.0, 1.0);
    }

    // Narrow-tail fallback: 32-point conditional Gauss–Legendre over the narrower marginal interval.
    let s = (1.0 - rho * rho).max(1e-30).sqrt();
    let (p0, p1, lo_other, hi_other) = if dpx <= dpy {
        (px0, px1, ay, by)
    } else {
        (py0, py1, ax, bx)
    };
    let mid = 0.5 * (p0 + p1);
    let half = 0.5 * (p1 - p0);
    let mut sum = 0.0_f64;
    for (&xq, &wq) in gl32_x.iter().zip(gl32_w.iter()) {
        let u = (mid + half * xq).clamp(1e-16, 1.0 - 1e-16);
        let z = norm_ppf(u);
        let lq = if lo_other.is_finite() {
            (lo_other - rho * z) / s
        } else {
            lo_other
        };
        let hq = if hi_other.is_finite() {
            (hi_other - rho * z) / s
        } else {
            hi_other
        };
        sum += wq * normal_slice_prob(lq, hq);
    }
    (half * sum).clamp(0.0, 1.0)
}

/// Closed-form Plackett derivative $\partial \pi_{ab} / \partial \rho$ (zero quadrature).
#[inline]
fn dcell_drho(ax: f64, bx: f64, ay: f64, by: f64, rho: f64) -> f64 {
    bivariate_normal_pdf(bx, by, rho)
        - bivariate_normal_pdf(ax, by, rho)
        - bivariate_normal_pdf(bx, ay, rho)
        + bivariate_normal_pdf(ax, ay, rho)
}

/// Internal Step-1 ordinal threshold summary `(n_cat, cum_probs, aug_thresholds, interior_thresholds)`.
type ThresholdsResult = (usize, Vec<f64>, Vec<f64>, Vec<f64>);

/// Compute Step-1 marginal cumulative proportions, augmented thresholds $\[-\infty, \hat{\tau}, +\infty\]$,
/// and interior thresholds for an ordinal vector with categories `0..K`.
fn compute_thresholds(y: &[usize]) -> SoResult<ThresholdsResult> {
    validate_non_empty("ordinal variable", y)?;
    let n = y.len();
    let max_cat = y.iter().copied().max().unwrap_or(0);
    let k = max_cat + 1;
    if k < 2 {
        return Err(SoError::InvalidInput(
            "ordinal variable must have at least 2 distinct categories".to_owned(),
        ));
    }
    let mut counts = vec![0usize; k];
    for &c in y {
        counts[c] += 1;
    }
    for (c, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            return Err(SoError::InvalidInput(format!(
                "ordinal variable has empty category {c} (categories must be dense 0..K-1 with non-zero margins)"
            )));
        }
    }
    let nf = n as f64;
    let mut cum_p = Vec::with_capacity(k + 1);
    cum_p.push(0.0);
    let mut run = 0usize;
    for &cnt in &counts {
        run += cnt;
        cum_p.push((run as f64) / nf);
    }
    cum_p[k] = 1.0;

    let mut aug_tau = Vec::with_capacity(k + 1);
    aug_tau.push(f64::NEG_INFINITY);
    let mut interior = Vec::with_capacity(k - 1);
    for &p in &cum_p[1..k] {
        let t = norm_ppf(p);
        aug_tau.push(t);
        interior.push(t);
    }
    aug_tau.push(f64::INFINITY);

    Ok((k, cum_p, aug_tau, interior))
}

/// Fit Step-2 polychoric MLE given contingency table `tab` ($K_x \times K_y$) and Step-1 thresholds.
#[allow(
    clippy::too_many_arguments,
    reason = "internal 2-step Olsson MLE helper sharing precomputed thresholds and quadrature nodes"
)]
fn fit_polychoric_step2(
    tab: &[Vec<f64>],
    tau_x: &[f64],
    tau_y: &[f64],
    cum_px: &[f64],
    cum_py: &[f64],
    gl32_x: &[f64],
    gl32_w: &[f64],
) -> SoResult<(f64, f64)> {
    let kx = tau_x.len() - 1;
    let ky = tau_y.len() - 1;

    let eval_nll = |rho: f64| -> f64 {
        let mut ll = NeumaierSum::new();
        for a in 0..kx {
            for b in 0..ky {
                let nab = tab[a][b];
                if nab > 0.0 {
                    let pab = cell_prob(
                        tau_x[a],
                        tau_x[a + 1],
                        tau_y[b],
                        tau_y[b + 1],
                        cum_px[a],
                        cum_px[a + 1],
                        cum_py[b],
                        cum_py[b + 1],
                        rho,
                        gl32_x,
                        gl32_w,
                    );
                    ll.add(nab * pab.max(1e-300).ln());
                }
            }
        }
        -ll.sum()
    };

    let (mut rho, _) = brent_min(eval_nll, -0.9999, 0.9999, 1e-10, 100)?;

    let eval_score = |r: f64| -> f64 {
        let mut sc = NeumaierSum::new();
        for a in 0..kx {
            for b in 0..ky {
                let nab = tab[a][b];
                if nab > 0.0 {
                    let pab = cell_prob(
                        tau_x[a],
                        tau_x[a + 1],
                        tau_y[b],
                        tau_y[b + 1],
                        cum_px[a],
                        cum_px[a + 1],
                        cum_py[b],
                        cum_py[b + 1],
                        r,
                        gl32_x,
                        gl32_w,
                    );
                    if pab > 1e-15 {
                        let dp = dcell_drho(tau_x[a], tau_x[a + 1], tau_y[b], tau_y[b + 1], r);
                        sc.add(nab * dp / pab);
                    }
                }
            }
        }
        sc.sum()
    };

    // High-precision root polish on exact Plackett score equation d ll / d rho = 0 to 1e-14.
    let lo_b = (rho - 1e-3).max(-0.9999);
    let hi_b = (rho + 1e-3).min(0.9999);
    if lo_b < hi_b {
        let s_lo = eval_score(lo_b);
        let s_hi = eval_score(hi_b);
        if s_lo.is_finite()
            && s_hi.is_finite()
            && ((s_lo >= 0.0 && s_hi <= 0.0) || (s_lo <= 0.0 && s_hi >= 0.0))
            && let Ok(r_root) = brent_root(eval_score, lo_b, hi_b, 1e-14, 80)
        {
            rho = r_root;
        }
    }

    let ll = -eval_nll(rho);
    Ok((rho, ll))
}

/// Pairwise expected information $\mathcal{I}_{\rho\rho}$, $\mathcal{I}_{\rho,\tau_x}$,
/// and $\mathcal{I}_{\rho,\tau_y}$ plus cell tables $(\pi_{ab}, \partial_\rho \pi_{ab})$
/// for exact Olsson / Muthén–Satorra casewise influence scores.
struct PairInfoTables {
    pi: Vec<Vec<f64>>,
    dpi_drho: Vec<Vec<f64>>,
    i_rr: f64,
    i_r_tx: Vec<f64>,
    i_r_ty: Vec<f64>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal expected-information evaluator for Olsson influence functions"
)]
fn compute_pair_info(
    tau_x: &[f64],
    tau_y: &[f64],
    cum_px: &[f64],
    cum_py: &[f64],
    rho: f64,
    gl32_x: &[f64],
    gl32_w: &[f64],
) -> PairInfoTables {
    let kx = tau_x.len() - 1;
    let ky = tau_y.len() - 1;
    let s = (1.0 - rho * rho).max(1e-30).sqrt();

    let mut pi = vec![vec![0.0_f64; ky]; kx];
    let mut dpi_drho = vec![vec![0.0_f64; ky]; kx];
    let mut i_rr = 0.0_f64;
    let mut i_r_tx = vec![0.0_f64; kx - 1];
    let mut i_r_ty = vec![0.0_f64; ky - 1];

    for a in 0..kx {
        for b in 0..ky {
            let p = cell_prob(
                tau_x[a],
                tau_x[a + 1],
                tau_y[b],
                tau_y[b + 1],
                cum_px[a],
                cum_px[a + 1],
                cum_py[b],
                cum_py[b + 1],
                rho,
                gl32_x,
                gl32_w,
            );
            let dp = dcell_drho(tau_x[a], tau_x[a + 1], tau_y[b], tau_y[b + 1], rho);
            pi[a][b] = p;
            dpi_drho[a][b] = dp;
            if p > 1e-15 {
                let ratio = dp / p;
                i_rr += dp * ratio;

                // Contribution to I_{rho, tau_x[k]}: only k = a+1 (sign +1) and k = a (sign -1).
                if a + 1 < kx {
                    let tk = tau_x[a + 1];
                    let lo = if tau_y[b].is_finite() {
                        (tau_y[b] - rho * tk) / s
                    } else {
                        tau_y[b]
                    };
                    let hi = if tau_y[b + 1].is_finite() {
                        (tau_y[b + 1] - rho * tk) / s
                    } else {
                        tau_y[b + 1]
                    };
                    let d_tx = norm_pdf(tk) * normal_slice_prob(lo, hi);
                    i_r_tx[a] += ratio * d_tx;
                }
                if a >= 1 {
                    let tk = tau_x[a];
                    let lo = if tau_y[b].is_finite() {
                        (tau_y[b] - rho * tk) / s
                    } else {
                        tau_y[b]
                    };
                    let hi = if tau_y[b + 1].is_finite() {
                        (tau_y[b + 1] - rho * tk) / s
                    } else {
                        tau_y[b + 1]
                    };
                    let d_tx = -norm_pdf(tk) * normal_slice_prob(lo, hi);
                    i_r_tx[a - 1] += ratio * d_tx;
                }

                // Contribution to I_{rho, tau_y[m]}: only m = b+1 (+1) and m = b (-1).
                if b + 1 < ky {
                    let tm = tau_y[b + 1];
                    let lo = if tau_x[a].is_finite() {
                        (tau_x[a] - rho * tm) / s
                    } else {
                        tau_x[a]
                    };
                    let hi = if tau_x[a + 1].is_finite() {
                        (tau_x[a + 1] - rho * tm) / s
                    } else {
                        tau_x[a + 1]
                    };
                    let d_ty = norm_pdf(tm) * normal_slice_prob(lo, hi);
                    i_r_ty[b] += ratio * d_ty;
                }
                if b >= 1 {
                    let tm = tau_y[b];
                    let lo = if tau_x[a].is_finite() {
                        (tau_x[a] - rho * tm) / s
                    } else {
                        tau_x[a]
                    };
                    let hi = if tau_x[a + 1].is_finite() {
                        (tau_x[a + 1] - rho * tm) / s
                    } else {
                        tau_x[a + 1]
                    };
                    let d_ty = -norm_pdf(tm) * normal_slice_prob(lo, hi);
                    i_r_ty[b - 1] += ratio * d_ty;
                }
            }
        }
    }

    PairInfoTables {
        pi,
        dpi_drho,
        i_rr,
        i_r_tx,
        i_r_ty,
    }
}

/// Build contingency table for pair `(x, y)` applying optional `zero_add` ONLY to $2 \times 2$
/// tables containing at least one zero cell (matching `lavaan`).
fn build_contingency_table(
    x: &[usize],
    y: &[usize],
    kx: usize,
    ky: usize,
    zero_add: Option<f64>,
) -> Vec<Vec<f64>> {
    let mut tab = vec![vec![0.0_f64; ky]; kx];
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        tab[xi][yi] += 1.0;
    }
    if kx == 2
        && ky == 2
        && let Some(add) = zero_add
        && add > 0.0
    {
        let has_zero = tab.iter().any(|row| row.contains(&0.0));
        if has_zero {
            for row in &mut tab {
                for cell in row.iter_mut() {
                    if *cell == 0.0 {
                        *cell += add;
                    }
                }
            }
        }
    }
    tab
}

/// Estimate the two-step Olsson (1979) polychoric correlation between two ordinal variables
/// `x` ($0 \dots K_x - 1$) and `y` ($0 \dots K_y - 1$).
///
/// When `zero_add` is `Some(v)` (e.g. `Some(0.5)` matching `lavaan`), `v` is added strictly to
/// zero cells of $2 \times 2$ tables only (higher-order tables are untouched).
///
/// # Errors
///
/// Returns [`SoError`] on empty/mismatched slices, fewer than 2 categories, or empty margins.
pub fn polychoric_corr(
    x: &[usize],
    y: &[usize],
    zero_add: Option<f64>,
) -> SoResult<PolychoricResult> {
    validate_non_empty("x", x)?;
    let n = x.len();
    if y.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "polychoric_corr y".to_owned(),
            expected: n,
            actual: y.len(),
        });
    }
    if let Some(za) = zero_add
        && (!za.is_finite() || za < 0.0)
    {
        return Err(SoError::InvalidInput(format!(
            "polychoric_corr zero_add must be finite and non-negative, got {za}"
        )));
    }
    let (kx, cum_px, tau_x, int_tx) = compute_thresholds(x)?;
    let (ky, cum_py, tau_y, int_ty) = compute_thresholds(y)?;
    let (gl32_x, gl32_w) = gauss_legendre_nodes_weights(32);

    let tab = build_contingency_table(x, y, kx, ky, zero_add);
    let (rho, ll) = fit_polychoric_step2(&tab, &tau_x, &tau_y, &cum_px, &cum_py, &gl32_x, &gl32_w)?;

    // Exact Olsson / Muthén–Satorra casewise influence variance for rho.
    let info = compute_pair_info(&tau_x, &tau_y, &cum_px, &cum_py, rho, &gl32_x, &gl32_w);
    let inv_irr = if info.i_rr > 1e-15 {
        1.0 / info.i_rr
    } else {
        0.0
    };
    let phi_tx: Vec<f64> = int_tx.iter().map(|&t| norm_pdf(t).max(1e-30)).collect();
    let phi_ty: Vec<f64> = int_ty.iter().map(|&t| norm_pdf(t).max(1e-30)).collect();

    let mut psi = Vec::with_capacity(n);
    let mut mean_psi = NeumaierSum::new();
    for i in 0..n {
        let a = x[i];
        let b = y[i];
        let p_ab = info.pi[a][b].max(1e-15);
        let mut num = info.dpi_drho[a][b] / p_ab;
        for (k, (&itx, &ph)) in info.i_r_tx.iter().zip(phi_tx.iter()).enumerate() {
            let ind = if a <= k { 1.0 } else { 0.0 };
            let psi_t = (ind - cum_px[k + 1]) / ph;
            num -= itx * psi_t;
        }
        for (m, (&ity, &ph)) in info.i_r_ty.iter().zip(phi_ty.iter()).enumerate() {
            let ind = if b <= m { 1.0 } else { 0.0 };
            let psi_t = (ind - cum_py[m + 1]) / ph;
            num -= ity * psi_t;
        }
        let val = inv_irr * num;
        psi.push(val);
        mean_psi.add(val);
    }
    let nf = n as f64;
    let mu = mean_psi.sum() / nf;
    let mut ss = NeumaierSum::new();
    for &v in &psi {
        let d = v - mu;
        ss.add(d * d);
    }
    let var_rho = (ss.sum() / (nf * nf)).max(0.0);

    Ok(PolychoricResult {
        rho,
        std_error: var_rho.sqrt(),
        thresholds_x: int_tx,
        thresholds_y: int_ty,
        log_likelihood: ll,
        n_obs: n,
    })
}

/// Estimate the tetrachoric correlation between two binary (`bool`) variables.
///
/// Delegates to [`polychoric_corr`] with `false -> 0` and `true -> 1`.
///
/// # Errors
///
/// Returns [`SoError`] on empty/mismatched slices or degenerate constant margins.
pub fn tetrachoric_corr(
    x: &[bool],
    y: &[bool],
    zero_add: Option<f64>,
) -> SoResult<PolychoricResult> {
    let xu: Vec<usize> = x.iter().map(|&b| usize::from(b)).collect();
    let yu: Vec<usize> = y.iter().map(|&b| usize::from(b)).collect();
    polychoric_corr(&xu, &yu, zero_add)
}

/// Estimate the two-step Olsson (1982) polyserial correlation between continuous `x_cont`
/// and ordinal `y_ord` ($0 \dots K_y - 1$).
///
/// # Errors
///
/// Returns [`SoError`] on empty/mismatched slices, non-finite `x_cont`, zero variance in
/// `x_cont`, or empty ordinal margins.
pub fn polyserial_corr(x_cont: &[f64], y_ord: &[usize]) -> SoResult<PolyserialResult> {
    validate_non_empty("x_cont", x_cont)?;
    validate_finite_slice("x_cont", x_cont)?;
    let n = x_cont.len();
    if y_ord.len() != n {
        return Err(SoError::DimensionMismatch {
            context: "polyserial_corr y_ord".to_owned(),
            expected: n,
            actual: y_ord.len(),
        });
    }
    let (_, _, tau_y, int_ty) = compute_thresholds(y_ord)?;

    let nf = n as f64;
    let mean_x = NeumaierSum::from_slice(x_cont).sum() / nf;
    let mut var_acc = NeumaierSum::new();
    for &xi in x_cont {
        let d = xi - mean_x;
        var_acc.add(d * d);
    }
    let sd_ml = (var_acc.sum() / nf).sqrt();
    if !sd_ml.is_finite() || sd_ml <= 1e-15 {
        return Err(SoError::InvalidInput(
            "polyserial_corr requires non-constant continuous variable x_cont".to_owned(),
        ));
    }
    let z: Vec<f64> = x_cont.iter().map(|&xi| (xi - mean_x) / sd_ml).collect();

    let eval_nll = |rho: f64| -> f64 {
        let s = (1.0 - rho * rho).max(1e-30).sqrt();
        let mut ll = NeumaierSum::new();
        for i in 0..n {
            let b = y_ord[i];
            let lo = if tau_y[b].is_finite() {
                (tau_y[b] - rho * z[i]) / s
            } else {
                tau_y[b]
            };
            let hi = if tau_y[b + 1].is_finite() {
                (tau_y[b + 1] - rho * z[i]) / s
            } else {
                tau_y[b + 1]
            };
            let p = normal_slice_prob(lo, hi);
            ll.add(p.max(1e-300).ln());
        }
        -ll.sum()
    };

    let (mut rho, _) = brent_min(eval_nll, -0.9999, 0.9999, 1e-10, 100)?;

    // Safeguarded Newton polish and observed Fisher information SE.
    let eval_score_info = |r: f64| -> (f64, f64) {
        let omr2 = (1.0 - r * r).max(1e-30);
        let s = omr2.sqrt();
        let inv_s3 = 1.0 / (omr2 * s);
        let mut sc = 0.0_f64;
        let mut info = 0.0_f64;
        for i in 0..n {
            let b = y_ord[i];
            let zi = z[i];
            let lo = if tau_y[b].is_finite() {
                (tau_y[b] - r * zi) / s
            } else {
                tau_y[b]
            };
            let hi = if tau_y[b + 1].is_finite() {
                (tau_y[b + 1] - r * zi) / s
            } else {
                tau_y[b + 1]
            };
            let p = normal_slice_prob(lo, hi);
            if p > 1e-15 {
                let d_hi = if tau_y[b + 1].is_finite() {
                    norm_pdf(hi) * (r * tau_y[b + 1] - zi) * inv_s3
                } else {
                    0.0
                };
                let d_lo = if tau_y[b].is_finite() {
                    norm_pdf(lo) * (r * tau_y[b] - zi) * inv_s3
                } else {
                    0.0
                };
                let dp = d_hi - d_lo;
                let g = dp / p;
                sc += g;
                info += g * g;
            }
        }
        (sc, info)
    };

    for _ in 0..10 {
        let (sc, info) = eval_score_info(rho);
        if !sc.is_finite() || !info.is_finite() || info <= 1e-15 {
            break;
        }
        let step = (sc / info).clamp(-0.1, 0.1);
        let cur = eval_nll(rho);
        let cand = (rho + step).clamp(-0.9999, 0.9999);
        if eval_nll(cand) <= cur {
            let delta = (cand - rho).abs();
            rho = cand;
            if delta <= 1e-12 {
                break;
            }
        } else {
            break;
        }
    }

    let (_, info) = eval_score_info(rho);
    let std_error = if info > 1e-15 {
        (1.0 / info).sqrt()
    } else {
        0.0
    };
    let ll = -eval_nll(rho);

    Ok(PolyserialResult {
        rho,
        std_error,
        thresholds: int_ty,
        log_likelihood: ll,
        n_obs: n,
    })
}

/// Estimate the full $p \times p$ polychoric correlation matrix, per-variable thresholds,
/// and exact Olsson / Muthén–Satorra joint asymptotic covariance matrix $\hat{\Gamma}$
/// from column-wise ordinal vectors `columns[j][i]` ($0 \dots K_j - 1$).
///
/// # Errors
///
/// Returns [`SoError`] on empty input, mismatched column lengths, fewer than 2 variables,
/// or degenerate margins.
pub fn polychoric_matrix(
    columns: &[Vec<usize>],
    zero_add: Option<f64>,
) -> SoResult<PolychoricMatrixResult> {
    let p = columns.len();
    if p < 2 {
        return Err(SoError::InvalidInput(format!(
            "polychoric_matrix requires at least 2 ordinal variables, got {p}"
        )));
    }
    let n = columns[0].len();
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "polychoric_matrix".to_owned(),
            required: 2,
            actual: n,
        });
    }
    for (j, col) in columns.iter().enumerate() {
        if col.len() != n {
            return Err(SoError::DimensionMismatch {
                context: format!("polychoric_matrix column {j}"),
                expected: n,
                actual: col.len(),
            });
        }
    }
    if let Some(za) = zero_add
        && (!za.is_finite() || za < 0.0)
    {
        return Err(SoError::InvalidInput(format!(
            "polychoric_matrix zero_add must be finite and non-negative, got {za}"
        )));
    }

    let mut n_categories = Vec::with_capacity(p);
    let mut cum_ps = Vec::with_capacity(p);
    let mut aug_taus = Vec::with_capacity(p);
    let mut thresholds = Vec::with_capacity(p);
    let mut thr_offsets = Vec::with_capacity(p);
    let mut total_thr = 0usize;

    for col in columns {
        let (k, cp, at, it) = compute_thresholds(col)?;
        thr_offsets.push(total_thr);
        total_thr += k - 1;
        n_categories.push(k);
        cum_ps.push(cp);
        aug_taus.push(at);
        thresholds.push(it);
    }

    // Strictly lower-triangular correlation pairs (i > j) in column-major order matching vech.
    let mut pairs = Vec::with_capacity((p * (p - 1)) / 2);
    for j in 0..p {
        for i in (j + 1)..p {
            pairs.push((i, j));
        }
    }
    let n_pairs = pairs.len();
    let (gl32_x, gl32_w) = gauss_legendre_nodes_weights(32);

    // Parallel pairwise Step-2 estimation and expected-information tables.
    let pair_fits: Vec<(f64, PairInfoTables)> = pairs
        .par_iter()
        .map(|&(i, j)| -> SoResult<(f64, PairInfoTables)> {
            let tab = build_contingency_table(
                &columns[i],
                &columns[j],
                n_categories[i],
                n_categories[j],
                zero_add,
            );
            let (rho, _) = fit_polychoric_step2(
                &tab,
                &aug_taus[i],
                &aug_taus[j],
                &cum_ps[i],
                &cum_ps[j],
                &gl32_x,
                &gl32_w,
            )?;
            let info = compute_pair_info(
                &aug_taus[i],
                &aug_taus[j],
                &cum_ps[i],
                &cum_ps[j],
                rho,
                &gl32_x,
                &gl32_w,
            );
            Ok((rho, info))
        })
        .collect::<SoResult<Vec<_>>>()?;

    let mut corr = Mat::<f64>::identity(p, p);
    for (&(i, j), (rho, _)) in pairs.iter().zip(pair_fits.iter()) {
        corr[(i, j)] = *rho;
        corr[(j, i)] = *rho;
    }
    symmetrize(&mut corr)?;

    // Build N x M casewise influence matrix Psi = [psi(tau), psi(rho)].
    let m_tot = total_thr + n_pairs;
    let mut psi = Mat::<f64>::zeros(n, m_tot);

    let phi_taus: Vec<Vec<f64>> = thresholds
        .iter()
        .map(|ts| ts.iter().map(|&t| norm_pdf(t).max(1e-30)).collect())
        .collect();

    // Threshold influence columns.
    for j in 0..p {
        let off = thr_offsets[j];
        let k_thr = thresholds[j].len();
        let col = &columns[j];
        let cp = &cum_ps[j];
        let ph = &phi_taus[j];
        for row in 0..n {
            let y_val = col[row];
            for k in 0..k_thr {
                let ind = if y_val <= k { 1.0 } else { 0.0 };
                psi[(row, off + k)] = (ind - cp[k + 1]) / ph[k];
            }
        }
    }

    // Correlation influence columns.
    for (pair_idx, (&(i_var, j_var), (_, info))) in pairs.iter().zip(pair_fits.iter()).enumerate() {
        let inv_irr = if info.i_rr > 1e-15 {
            1.0 / info.i_rr
        } else {
            0.0
        };
        let off_i = thr_offsets[i_var];
        let off_j = thr_offsets[j_var];
        let col_i = &columns[i_var];
        let col_j = &columns[j_var];
        let target_col = total_thr + pair_idx;

        for row in 0..n {
            let a = col_i[row];
            let b = col_j[row];
            let p_ab = info.pi[a][b].max(1e-15);
            let mut num = info.dpi_drho[a][b] / p_ab;
            for (k, &itx) in info.i_r_tx.iter().enumerate() {
                num -= itx * psi[(row, off_i + k)];
            }
            for (m, &ity) in info.i_r_ty.iter().enumerate() {
                num -= ity * psi[(row, off_j + m)];
            }
            psi[(row, target_col)] = inv_irr * num;
        }
    }

    // Center columns of Psi and form exact symmetric PSD Gamma = (1 / N) * Psi_c^T Psi_c.
    let nf = n as f64;
    for col_idx in 0..m_tot {
        let mut s = NeumaierSum::new();
        for row in 0..n {
            s.add(psi[(row, col_idx)]);
        }
        let mu = s.sum() / nf;
        for row in 0..n {
            psi[(row, col_idx)] -= mu;
        }
    }

    let mut gamma = gram_xtx(psi.as_ref())?;
    mat_scal_in_place(1.0 / nf, gamma.as_mut())?;
    symmetrize(&mut gamma)?;

    let mut gamma_corr = Mat::from_fn(n_pairs, n_pairs, |r, c| {
        gamma[(total_thr + r, total_thr + c)]
    });
    symmetrize(&mut gamma_corr)?;

    Ok(PolychoricMatrixResult {
        corr,
        thresholds,
        n_categories,
        gamma,
        gamma_corr,
        n_obs: n,
    })
}

/// Convert an integer-valued $N \times p$ ordinal matrix `MatRef<'_, f64>` into dense `0..K_j-1`
/// category columns and compute [`polychoric_matrix`].
///
/// Accepts arbitrary finite integer-valued ordinal codes per column (sorted ascending and mapped
/// to dense `0..K_j-1`).
///
/// # Errors
///
/// Returns [`SoError`] if any entry is non-finite or non-integer, or if fewer than 2 categories exist.
pub fn polychoric_matrix_from_mat(
    data: MatRef<'_, f64>,
    zero_add: Option<f64>,
) -> SoResult<PolychoricMatrixResult> {
    let n = data.nrows();
    let p = data.ncols();
    if p < 2 {
        return Err(SoError::InvalidInput(format!(
            "polychoric_matrix_from_mat requires at least 2 columns, got {p}"
        )));
    }
    if n < 2 {
        return Err(SoError::InsufficientObservations {
            context: "polychoric_matrix_from_mat".to_owned(),
            required: 2,
            actual: n,
        });
    }
    validate_finite_mat("polychoric_matrix_from_mat", data)?;

    let mut cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut raw = Vec::with_capacity(n);
        for i in 0..n {
            let v = data[(i, j)];
            if (v - v.round()).abs() > 1e-9 {
                return Err(SoError::InvalidInput(format!(
                    "ordinal column {j} row {i} must be integer-valued, got {v}"
                )));
            }
            raw.push(v.round() as i64);
        }
        let mut levels = raw.clone();
        levels.sort_unstable();
        levels.dedup();
        if levels.len() < 2 {
            return Err(SoError::InvalidInput(format!(
                "ordinal column {j} must contain at least 2 distinct levels"
            )));
        }
        let coded: Vec<usize> = raw
            .iter()
            .map(|&v| levels.partition_point(|&lv| lv < v))
            .collect();
        cols.push(coded);
    }

    polychoric_matrix(&cols, zero_add)
}
