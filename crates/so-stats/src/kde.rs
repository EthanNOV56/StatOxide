//! Univariate and multivariate kernel density estimation (KDE).
//!
//! - [`Kde1d`]: Six canonical kernels (`Gaussian`, `Epanechnikov`, `Triangular`,
//!   `Biweight`, `Cosine`, `Uniform`), Scott / Silverman / Sheather–Jones plug-in
//!   bandwidth selection (`so_optim::brent_root`), exact evaluation, and
//!   $O(N + M \log M)$ FFT-binned convolution (`evaluate_grid_fft` via `so_linalg::fft`).
//! - [`KdeNd`]: Multivariate Gaussian KDE with Cholesky-factored Scott/Silverman
//!   covariance bandwidth matrix and zero-allocation triangular Mahalanobis solves.

use std::f64::consts::{FRAC_PI_2, PI};

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice, validate_positive};
use so_linalg::fft::{convolve_circular_rfft, raw_autocorrelation_rfft};
use so_linalg::{
    CholeskySolver, Mat, MatRef, l2_norm, mat_scal_in_place, solve_lower_in_place,
    validate_finite_mat,
};
use so_optim::brent_root;
use so_special::{NeumaierSum, logsumexp, norm_ppf};

use crate::correlation::cov_matrix;
use crate::descriptive::{
    QuantileMethod, mean_and_sse, quantile_sorted_unchecked, sorted_finite, validate_finite_scalar,
    validate_min_len_finite,
};

/// Kernel function $K(u)$ supported by [`Kde1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelKind {
    /// Standard normal kernel $\phi(u) = \frac{1}{\sqrt{2\pi}} e^{-u^2 / 2}$.
    #[default]
    Gaussian,
    /// Epanechnikov quadratic kernel $\frac{3}{4}(1 - u^2)\,\mathbf{1}_{|u| \le 1}$.
    Epanechnikov,
    /// Triangular kernel $(1 - |u|)\,\mathbf{1}_{|u| \le 1}$.
    Triangular,
    /// Quartic (biweight) kernel $\frac{15}{16}(1 - u^2)^2\,\mathbf{1}_{|u| \le 1}$.
    Biweight,
    /// Cosine kernel $\frac{\pi}{4}\cos(\frac{\pi}{2} u)\,\mathbf{1}_{|u| \le 1}$.
    Cosine,
    /// Uniform (boxcar) kernel $\frac{1}{2}\,\mathbf{1}_{|u| \le 1}$.
    Uniform,
}

impl KernelKind {
    /// Evaluate normalized kernel density $K(u)$.
    #[inline]
    #[must_use]
    pub fn eval(self, u: f64) -> f64 {
        match self {
            Self::Gaussian => (-0.5 * u * u).exp() / (2.0 * PI).sqrt(),
            Self::Epanechnikov => {
                if u.abs() <= 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
            Self::Triangular => {
                let a = u.abs();
                if a <= 1.0 { 1.0 - a } else { 0.0 }
            }
            Self::Biweight => {
                if u.abs() <= 1.0 {
                    let t = 1.0 - u * u;
                    0.9375 * t * t
                } else {
                    0.0
                }
            }
            Self::Cosine => {
                if u.abs() <= 1.0 {
                    0.25 * PI * (FRAC_PI_2 * u).cos()
                } else {
                    0.0
                }
            }
            Self::Uniform => {
                if u.abs() <= 1.0 {
                    0.5
                } else {
                    0.0
                }
            }
        }
    }

    /// Second moment $\mu_2(K) = \int u^2 K(u)\,du$.
    #[inline]
    #[must_use]
    pub fn variance(self) -> f64 {
        match self {
            Self::Gaussian => 1.0,
            Self::Epanechnikov => 0.2,
            Self::Triangular => 1.0 / 6.0,
            Self::Biweight => 1.0 / 7.0,
            Self::Cosine => 1.0 - 8.0 / (PI * PI),
            Self::Uniform => 1.0 / 3.0,
        }
    }

    /// Kernel roughness $R(K) = \int K(u)^2\,du$.
    #[inline]
    #[must_use]
    pub fn roughness(self) -> f64 {
        match self {
            Self::Gaussian => 0.5 / PI.sqrt(),
            Self::Epanechnikov => 0.6,
            Self::Triangular => 2.0 / 3.0,
            Self::Biweight => 5.0 / 7.0,
            Self::Cosine => PI * PI / 16.0,
            Self::Uniform => 0.5,
        }
    }

    /// Canonical AMISE bandwidth multiplier relative to the Gaussian kernel.
    #[inline]
    fn canonical_scale_from_gaussian(self) -> f64 {
        if self == Self::Gaussian {
            return 1.0;
        }
        let r_gauss = 0.5 / PI.sqrt();
        let mu2 = self.variance();
        ((self.roughness() / (mu2 * mu2)) / r_gauss).powf(0.2)
    }
}

/// Bandwidth selection rule for [`Kde1d`] and [`KdeNd`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "rule", content = "value", rename_all = "snake_case")]
pub enum BandwidthRule {
    /// Scott's normal reference rule ($n^{-1/(d+4)}$).
    Scott,
    /// Silverman's robust rule of thumb ($0.9 \min(\hat{\sigma}, \mathrm{IQR}/1.349)\,n^{-1/5}$ in 1D).
    #[default]
    Silverman,
    /// Sheather & Jones (1991) solve-the-equation plug-in selector (1D only).
    SheatherJones,
    /// User-specified strictly positive bandwidth (scalar $h$ in 1D; covariance scale factor in $d$D).
    Fixed(f64),
}

/// Linearly bin 1D data onto a uniform grid `[grid_min, grid_min + (n_bins - 1) * delta]`.
fn linear_bin_1d(data: &[f64], grid_min: f64, delta: f64, n_bins: usize) -> Vec<f64> {
    let mut counts = vec![0.0_f64; n_bins];
    let inv_delta = 1.0 / delta;
    let last = n_bins - 1;
    for &x in data {
        let pos = (x - grid_min) * inv_delta;
        if pos < 0.0 || pos > (last as f64) {
            continue;
        }
        let idx = (pos.floor() as usize).min(last);
        if idx == last {
            counts[last] += 1.0;
        } else {
            let frac = pos - (idx as f64);
            counts[idx] += 1.0 - frac;
            counts[idx + 1] += frac;
        }
    }
    counts
}

/// FFT-accelerated bin-count autocorrelation $A_d = \sum_{k=0}^{M-1-d} c_k c_{k+d}$ ($d = 0..M$).
fn bin_autocorrelation_fft(counts: &[f64]) -> SoResult<Vec<f64>> {
    let mut conv = raw_autocorrelation_rfft(counts)?;
    for v in &mut conv {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    Ok(conv)
}

/// Gaussian 4th derivative $\phi^{(4)}(u) = (u^4 - 6u^2 + 3)\phi(u)$.
#[inline]
fn gauss_deriv4(u: f64) -> f64 {
    let u2 = u * u;
    (u2 * u2 - 6.0 * u2 + 3.0) * (-0.5 * u2).exp() / (2.0 * PI).sqrt()
}

/// Gaussian 6th derivative $\phi^{(6)}(u) = (u^6 - 15u^4 + 45u^2 - 15)\phi(u)$.
#[inline]
fn gauss_deriv6(u: f64) -> f64 {
    let u2 = u * u;
    (u2 * u2 * u2 - 15.0 * u2 * u2 + 45.0 * u2 - 15.0) * (-0.5 * u2).exp() / (2.0 * PI).sqrt()
}

/// Evaluate binned density-derivative functional $\hat{\psi}_r(\alpha)$ for $r \in \{4, 6\}$.
fn eval_psi_binned(autocorr: &[f64], delta: f64, n: f64, alpha: f64, order: usize) -> f64 {
    let deriv = if order == 4 {
        gauss_deriv4
    } else {
        gauss_deriv6
    };
    let mut sum = deriv(0.0) * autocorr[0];
    let inv_alpha = 1.0 / alpha;
    for (d, &ad) in autocorr.iter().enumerate().skip(1) {
        if ad == 0.0 {
            continue;
        }
        let u = (d as f64) * delta * inv_alpha;
        if u > 9.0 {
            break;
        }
        sum += 2.0 * deriv(u) * ad;
    }
    sum / (n * (n - 1.0) * alpha.powi((order + 1) as i32))
}

/// Sheather & Jones (1991) solve-the-equation (STE) Gaussian-kernel plug-in bandwidth.
fn sheather_jones_bandwidth(sorted: &[f64], sd: f64, iqr_val: f64) -> SoResult<f64> {
    let n = sorted.len() as f64;
    let iqr_scale = if iqr_val > 0.0 {
        iqr_val / (2.0 * norm_ppf(0.75))
    } else {
        sd
    };
    let sigma = sd.min(iqr_scale);
    let h_silv = 0.9 * sigma * n.powf(-0.2);

    let x_min = sorted[0];
    let x_max = sorted[sorted.len() - 1];
    let span = x_max - x_min;
    if span <= 0.0 || sigma <= 0.0 {
        return Ok(h_silv);
    }

    let m = 512usize;
    let delta = span / ((m - 1) as f64);
    let counts = linear_bin_1d(sorted, x_min, delta, m);
    let autocorr = bin_autocorrelation_fft(&counts)?;

    let b = 1.23 * sigma * n.powf(-1.0 / 9.0);
    let a = 1.24 * sigma * n.powf(-1.0 / 7.0);
    let td = -eval_psi_binned(&autocorr, delta, n, b, 6);
    let sd_hat = eval_psi_binned(&autocorr, delta, n, a, 4);
    if td <= 0.0 || sd_hat <= 0.0 || !td.is_finite() || !sd_hat.is_finite() {
        return Ok(h_silv);
    }

    let r_phi = 0.5 / PI.sqrt();
    let alpha_const = 1.357 * (sd_hat / td).powf(1.0 / 7.0);

    let residual = |h: f64| -> f64 {
        let alpha2 = alpha_const * h.powf(5.0 / 7.0);
        let psi4 = eval_psi_binned(&autocorr, delta, n, alpha2, 4);
        if psi4 <= 0.0 || !psi4.is_finite() {
            return h;
        }
        h - (r_phi / (n * psi4)).powf(0.2)
    };

    let mut lo = 0.1 * h_silv;
    let mut hi = 2.0 * h_silv;
    let mut flo = residual(lo);
    let mut fhi = residual(hi);
    for _ in 0..16 {
        if flo * fhi <= 0.0 {
            break;
        }
        if flo > 0.0 {
            lo *= 0.5;
            flo = residual(lo);
        } else {
            hi *= 2.0;
            fhi = residual(hi);
        }
    }

    Ok(if flo * fhi <= 0.0 {
        brent_root(residual, lo, hi, 1e-10 * h_silv, 100).unwrap_or(h_silv)
    } else {
        h_silv
    })
}

/// Univariate kernel density estimator supporting exact evaluation and FFT-binned grid evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Kde1d {
    data: Vec<f64>,
    bandwidth: f64,
    kernel: KernelKind,
}

impl Kde1d {
    /// Fit a 1D kernel density estimator with the chosen [`KernelKind`] and [`BandwidthRule`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if `data.len() < 2` (for automatic rules)
    /// or `data.is_empty()` (for `Fixed`), [`SoError::NonFiniteInput`] on non-finite values,
    /// or [`SoError::InvalidInput`] if bandwidth is non-positive or data has zero dispersion
    /// under an automatic bandwidth rule.
    pub fn fit(data: &[f64], kernel: KernelKind, rule: BandwidthRule) -> SoResult<Self> {
        let bandwidth = match rule {
            BandwidthRule::Fixed(h) => {
                validate_min_len_finite("Kde1d::fit", "data", data, 1)?;
                validate_positive("bandwidth", h)?;
                h
            }
            BandwidthRule::Scott | BandwidthRule::Silverman | BandwidthRule::SheatherJones => {
                validate_min_len_finite("Kde1d::fit", "data", data, 2)?;
                let sorted = sorted_finite("data", data)?;
                let (_, sse) = mean_and_sse(&sorted);
                let sd = (sse / ((sorted.len() - 1) as f64)).sqrt();
                if sd <= 0.0 {
                    return Err(SoError::InvalidInput(
                        "Kde1d::fit: automatic bandwidth requires non-zero sample variance"
                            .to_owned(),
                    ));
                }
                let n = sorted.len() as f64;
                let h_gauss = match rule {
                    BandwidthRule::Scott => sd * n.powf(-0.2),
                    BandwidthRule::Silverman => {
                        let iqr_val = quantile_sorted_unchecked(&sorted, 0.75, QuantileMethod::R7)
                            - quantile_sorted_unchecked(&sorted, 0.25, QuantileMethod::R7);
                        let spread = if iqr_val > 0.0 {
                            sd.min(iqr_val / (2.0 * norm_ppf(0.75)))
                        } else {
                            sd
                        };
                        0.9 * spread * n.powf(-0.2)
                    }
                    BandwidthRule::SheatherJones => {
                        let iqr_val = quantile_sorted_unchecked(&sorted, 0.75, QuantileMethod::R7)
                            - quantile_sorted_unchecked(&sorted, 0.25, QuantileMethod::R7);
                        sheather_jones_bandwidth(&sorted, sd, iqr_val)?
                    }
                    BandwidthRule::Fixed(h) => h,
                };
                h_gauss * kernel.canonical_scale_from_gaussian()
            }
        };

        Ok(Self {
            data: data.to_vec(),
            bandwidth,
            kernel,
        })
    }

    /// Selected smoothing bandwidth $h > 0$.
    #[must_use]
    pub const fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    /// Smoothing kernel used by this estimator.
    #[must_use]
    pub const fn kernel(&self) -> KernelKind {
        self.kernel
    }

    /// Exact density evaluation $\hat{f}(x) = \frac{1}{n h}\sum_{i=1}^n K\!\left(\frac{x - x_i}{h}\right)$.
    #[must_use]
    pub fn evaluate(&self, x: f64) -> f64 {
        let inv_h = 1.0 / self.bandwidth;
        let mut sum = NeumaierSum::new();
        for &xi in &self.data {
            sum.add(self.kernel.eval((x - xi) * inv_h));
        }
        sum.sum() / ((self.data.len() as f64) * self.bandwidth)
    }

    /// Exact density evaluation over an arbitrary slice of query points.
    #[must_use]
    pub fn evaluate_slice(&self, grid: &[f64]) -> Vec<f64> {
        grid.iter().map(|&x| self.evaluate(x)).collect()
    }

    /// Fast $O(N + M \log M)$ FFT-binned density evaluation on a uniform grid
    /// `[min, max]` of `n_grid >= 2` points using `so_linalg::fft::convolve_circular_rfft`.
    ///
    /// Automatically pads the internal convolution grid when data extend beyond
    /// `[min, max]` so boundary leakage is avoided.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::NonFiniteInput`] if `min` or `max` is non-finite, or
    /// [`SoError::InvalidInput`] if `min >= max` or `n_grid < 2`.
    pub fn evaluate_grid_fft(
        &self,
        min: f64,
        max: f64,
        n_grid: usize,
    ) -> SoResult<(Vec<f64>, Vec<f64>)> {
        validate_finite_scalar("min", min)?;
        validate_finite_scalar("max", max)?;
        if min >= max {
            return Err(SoError::InvalidInput(format!(
                "evaluate_grid_fft requires min < max, got [{min}, {max}]"
            )));
        }
        if n_grid < 2 {
            return Err(SoError::InvalidInput(format!(
                "evaluate_grid_fft requires n_grid >= 2, got {n_grid}"
            )));
        }

        let delta = (max - min) / ((n_grid - 1) as f64);
        let grid: Vec<f64> = (0..n_grid).map(|k| min + (k as f64) * delta).collect();

        // Pad left/right if data points lie outside [min, max] within kernel influence.
        let mut data_min = f64::INFINITY;
        let mut data_max = f64::NEG_INFINITY;
        for &x in &self.data {
            if x < data_min {
                data_min = x;
            }
            if x > data_max {
                data_max = x;
            }
        }
        let max_pad = n_grid.max(256);
        let pad_left = if data_min < min {
            (((min - data_min) / delta).ceil() as usize).min(max_pad)
        } else {
            0
        };
        let pad_right = if data_max > max {
            (((data_max - max) / delta).ceil() as usize).min(max_pad)
        } else {
            0
        };

        let ext_len = pad_left + n_grid + pad_right;
        let ext_min = min - (pad_left as f64) * delta;
        let counts = linear_bin_1d(&self.data, ext_min, delta, ext_len);

        let min_pad = ext_len.checked_mul(2).ok_or_else(|| {
            SoError::InvalidInput("evaluate_grid_fft padding overflow".to_owned())
        })?;
        let p = min_pad.checked_next_power_of_two().ok_or_else(|| {
            SoError::InvalidInput("evaluate_grid_fft padding overflow".to_owned())
        })?;
        let mut sig = vec![0.0_f64; p];
        sig[..ext_len].copy_from_slice(&counts);

        let scale = 1.0 / ((self.data.len() as f64) * self.bandwidth);
        let inv_h = 1.0 / self.bandwidth;
        let mut kern = vec![0.0_f64; p];
        kern[0] = scale * self.kernel.eval(0.0);
        for d in 1..ext_len {
            let k_val = scale * self.kernel.eval((d as f64) * delta * inv_h);
            if k_val != 0.0 {
                kern[d] = k_val;
                kern[p - d] = k_val;
            }
        }

        let conv = convolve_circular_rfft(&sig, &kern)?;

        let density: Vec<f64> = conv[pad_left..pad_left + n_grid]
            .iter()
            .map(|&v| v.max(0.0))
            .collect();
        Ok((grid, density))
    }
}

/// Multivariate Gaussian kernel density estimator backed by a Cholesky-factored
/// covariance bandwidth matrix $H = f^2 \hat{\Sigma}$.
#[derive(Debug, Clone)]
pub struct KdeNd {
    data: Mat<f64>,
    chol: CholeskySolver,
    log_norm_const: f64,
    bandwidth_factor: f64,
}

impl KdeNd {
    /// Fit a multivariate Gaussian KDE on an $n \times d$ observation matrix (`n > d`).
    ///
    /// Supports [`BandwidthRule::Scott`] ($f = n^{-1/(d+4)}$),
    /// [`BandwidthRule::Silverman`] ($f = (n(d+2)/4)^{-1/(d+4)}$), and
    /// [`BandwidthRule::Fixed`] (explicit positive scale factor $f$ multiplying $\hat{\Sigma}^{1/2}$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::UnsupportedOperation`] if [`BandwidthRule::SheatherJones`] is passed,
    /// [`SoError::InsufficientObservations`] if `n <= d`, [`SoError::InvalidInput`] if
    /// `d == 0` or a fixed factor is non-positive, [`SoError::NonFiniteInput`] on non-finite
    /// data, or [`SoError::SingularMatrix`] if the sample covariance matrix is not SPD.
    pub fn fit(data: MatRef<'_, f64>, rule: BandwidthRule) -> SoResult<Self> {
        let n = data.nrows();
        let d = data.ncols();
        if d == 0 {
            return Err(SoError::InvalidInput(
                "KdeNd::fit: data must have at least one dimension".to_owned(),
            ));
        }
        if n <= d {
            return Err(SoError::InsufficientObservations {
                context: "KdeNd::fit (requires n > d for SPD covariance)".to_owned(),
                required: d + 1,
                actual: n,
            });
        }
        validate_finite_mat("data", data)?;

        let nf = n as f64;
        let df = d as f64;
        let factor = match rule {
            BandwidthRule::Scott => nf.powf(-1.0 / (df + 4.0)),
            BandwidthRule::Silverman => (nf * (df + 2.0) / 4.0).powf(-1.0 / (df + 4.0)),
            BandwidthRule::Fixed(f) => {
                validate_positive("bandwidth_factor", f)?;
                f
            }
            BandwidthRule::SheatherJones => {
                return Err(SoError::UnsupportedOperation(
                    "KdeNd::fit: Sheather-Jones bandwidth selection is 1D only; use Scott, Silverman, or Fixed".to_owned(),
                ));
            }
        };

        let mut h = cov_matrix(data, 1)?;
        let f2 = factor * factor;
        mat_scal_in_place(f2, h.as_mut())?;
        let chol = CholeskySolver::factor(h.as_ref())?;
        let log_norm_const = -nf.ln() - 0.5 * df * (2.0 * PI).ln() - 0.5 * chol.log_det();

        Ok(Self {
            data: data.to_owned_mat(),
            chol,
            log_norm_const,
            bandwidth_factor: factor,
        })
    }

    /// Ambient feature dimension $d$.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.data.ncols()
    }

    /// Covariance scaling factor $f$ where $H = f^2 \hat{\Sigma}$.
    #[must_use]
    pub const fn bandwidth_factor(&self) -> f64 {
        self.bandwidth_factor
    }

    /// Log-density $\ln \hat{f}(x)$ at a single query point $x \in \mathbb{R}^d$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `point.len() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `point` contains non-finite entries.
    pub fn log_pdf(&self, point: &[f64]) -> SoResult<f64> {
        let d = self.dim();
        if point.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "KdeNd::log_pdf point".to_owned(),
                expected: d,
                actual: point.len(),
            });
        }
        validate_finite_slice("point", point)?;

        let n = self.data.nrows();
        let l = self.chol.lower_factor();
        let mut u = vec![0.0_f64; d];
        let mut log_terms = Vec::with_capacity(n);

        for i in 0..n {
            for (r, slot) in u.iter_mut().enumerate() {
                *slot = point[r] - self.data[(i, r)];
            }
            solve_lower_in_place(l, &mut u)?;
            let nrm = l2_norm(&u);
            log_terms.push(-0.5 * (nrm * nrm));
        }
        Ok(self.log_norm_const + logsumexp(&log_terms))
    }

    /// Density $\hat{f}(x)$ at a single query point $x \in \mathbb{R}^d$.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::log_pdf`].
    pub fn pdf(&self, point: &[f64]) -> SoResult<f64> {
        Ok(self.log_pdf(point)?.exp())
    }

    /// Density evaluation for each row of an $m \times d$ query matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `points.ncols() != self.dim()`, or
    /// [`SoError::NonFiniteInput`] if `points` contains non-finite entries.
    pub fn pdf_mat(&self, points: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let d = self.dim();
        if points.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "KdeNd::pdf_mat columns".to_owned(),
                expected: d,
                actual: points.ncols(),
            });
        }
        validate_finite_mat("points", points)?;

        let m = points.nrows();
        let mut row_buf = vec![0.0_f64; d];
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            for (j, slot) in row_buf.iter_mut().enumerate() {
                *slot = points[(i, j)];
            }
            out.push(self.pdf(&row_buf)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use so_core::SoRng;
    use so_linalg::mat_from_row_major;

    use super::*;

    #[test]
    fn kde1d_fft_matches_exact_and_sheather_jones_tracks_optimal_bandwidth() {
        let mut rng = SoRng::seed(42);
        let data: Vec<f64> = (0..2000).map(|_| rng.standard_normal()).collect();

        let kde_sj = Kde1d::fit(&data, KernelKind::Gaussian, BandwidthRule::SheatherJones).unwrap();
        // Theoretical Gaussian AMISE optimal bandwidth ~ 1.059 * n^(-1/5) ~ 0.2316
        let target_h = 1.059 * (2000.0_f64).powf(-0.2);
        assert!(
            (kde_sj.bandwidth() - target_h).abs() < 0.03,
            "sj_h={}, target={target_h}",
            kde_sj.bandwidth()
        );

        let (grid, fft_dens) = kde_sj.evaluate_grid_fft(-4.5, 4.5, 256).unwrap();
        let exact_dens = kde_sj.evaluate_slice(&grid);
        let max_err = fft_dens
            .iter()
            .zip(exact_dens.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-3, "FFT vs exact max err={max_err}");

        // Density integrates to ~1 via trapezoid rule
        let dx = grid[1] - grid[0];
        let area: f64 = fft_dens.iter().sum::<f64>() * dx;
        assert!((area - 1.0).abs() < 0.01, "area={area}");

        // Epanechnikov kernel works cleanly
        let kde_ep = Kde1d::fit(&data, KernelKind::Epanechnikov, BandwidthRule::Silverman).unwrap();
        assert!(kde_ep.evaluate(0.0) > 0.3);

        // RFFT bin autocorrelation matches direct O(M^2) sum within energy-scaled 1e-12 tolerance.
        let counts = linear_bin_1d(&data, -4.0, 8.0 / 63.0, 64);
        let ac_rfft = bin_autocorrelation_fft(&counts).unwrap();
        let energy = ac_rfft[0].max(1.0);
        for (d, &got) in ac_rfft.iter().enumerate() {
            let exact: f64 = (0..counts.len() - d)
                .map(|k| counts[k] * counts[k + d])
                .sum();
            assert!(
                (got - exact).abs() <= 1e-12 * energy,
                "lag {d}: got={got}, exact={exact}, energy={energy}"
            );
        }
    }

    #[test]
    fn kdend_1d_matches_kde1d_and_2d_peaks_at_mean() {
        let mut rng = SoRng::seed(101);
        let x: Vec<f64> = (0..100).map(|_| rng.standard_normal()).collect();
        let kde1 = Kde1d::fit(&x, KernelKind::Gaussian, BandwidthRule::Scott).unwrap();
        let mat1 = mat_from_row_major(&x, x.len(), 1).unwrap();
        let kdend1 = KdeNd::fit(mat1.as_ref(), BandwidthRule::Scott).unwrap();

        for &q in &[-1.5, 0.0, 0.75, 2.0] {
            let p1 = kde1.evaluate(q);
            let pn = kdend1.pdf(&[q]).unwrap();
            assert!((p1 - pn).abs() < 1e-13, "1D parity: {p1} vs {pn}");
        }

        // 2D standard normal cloud: peak near (0, 0) > tail at (3, 3)
        let flat2: Vec<f64> = (0..300).map(|_| rng.standard_normal()).collect();
        let mat2 = mat_from_row_major(&flat2, 150, 2).unwrap();
        let kde2 = KdeNd::fit(mat2.as_ref(), BandwidthRule::Silverman).unwrap();
        let queries = mat_from_row_major(&[0.0, 0.0, 3.0, 3.0], 2, 2).unwrap();
        let dens = kde2.pdf_mat(queries.as_ref()).unwrap();
        assert!(dens[0] > 10.0 * dens[1]);
    }
}
