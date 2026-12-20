//! Dimension reduction, probabilistic & sparse PCA, exploratory factor analysis (EFA),
//! and regularized canonical correlation analysis (CCA).
//!
//! Includes:
//! - [`Pca`]: Exact thin-SVD Principal Component Analysis with deterministic sign convention
//! - [`RandomizedPca`]: Halko–Martinsson–Tropp randomized SVD with QR subspace iterations
//! - [`ProbabilisticPca`]: Tipping & Bishop (1999) closed-form MLE with marginal log-likelihood & BIC
//! - [`SparsePca`]: Zou–Hastie–Tibshirani alternating L1-penalized regression via `so_optim::solve_elastic_net_cd`
//! - [`FactorAnalysis`]: Jöreskog profiled ML, PAF, and MinRes with Varimax, Promax, and Oblimin rotations
//! - [`Cca`]: Regularized Canonical Correlation Analysis via whitened SVD + Wilks' $\Lambda$ Rao $F$-tests

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_non_negative, validate_positive};
use so_dist::{ChiSquared, ContinuousDist, FisherF};
use so_linalg::{
    CholeskySolver, LowRankPlusDiag, LuSolver, Mat, MatRef, SvdSolver, SymEigSolver, Workspace,
    frobenius_norm, gram_xtx, map_error, mat_axpy_in_place, mat_mul, mat_mul_t, mat_scal_in_place,
    mat_sub, syrk_plus_diag_into, validate_finite_mat,
};
use so_optim::{
    Bounds, CoordinateDescentConfig, DiffObjective, LbfgsConfig, OptimConfig, ScalarObjective,
    minimize_lbfgs_b, solve_elastic_net_cd,
};
use so_stats::corr_matrix;

use crate::utils::{
    aic_bic, center_and_scale, deterministic_sign_flip, invert_symmetric_safe, serde_mat,
    symmetrize, validate_data_mat,
};

// ============================================================================
// 1. Exact Thin-SVD PCA
// ============================================================================

/// Exact Principal Component Analysis computed via thin SVD with deterministic sign convention.
///
/// The right singular vectors (`components`, $p \times K$) are oriented so the largest-magnitude
/// entry in every column is non-negative.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of retained components $K$.
    pub n_components: usize,
    /// Whether columns were standardized to unit sample variance (`ddof = 1`).
    pub standardize: bool,
    /// Training feature means $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// Training feature scales (`1.0` when `!standardize`, sample SD when `standardize`).
    pub scale: Vec<f64>,
    /// Retained singular values $\sigma_1 \ge \dots \ge \sigma_K \ge 0$ of centered/scaled $Z$.
    pub singular_values: Vec<f64>,
    /// Explained variance $\lambda_k = \sigma_k^2 / (n - 1)$ per retained component.
    pub explained_variance: Vec<f64>,
    /// Fraction of total variance explained by each retained component.
    pub explained_variance_ratio: Vec<f64>,
    /// Total variance $\sum_{k=1}^{\min(n,p)} \lambda_k$ across all components.
    pub total_variance: f64,
    /// Orthonormal principal axes $V_K \in \mathbb{R}^{p \times K}$ (columns are eigenvectors).
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Principal component scores $T = Z V_K \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Factor-style loadings $L = V_K \operatorname{diag}(\sqrt{\lambda_k}) \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
}

impl Pca {
    /// Fit exact thin-SVD PCA retaining `n_components` principal components.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n < 2$, [`SoError::InvalidInput`] if
    /// `n_components == 0`, `n_components > min(n, p)`, or `standardize` encounters a constant
    /// column, or [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn fit(x: MatRef<'_, f64>, n_components: usize, standardize: bool) -> SoResult<Self> {
        validate_data_mat("Pca::fit", x, 2, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "Pca::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }

        let (z, mean, scale) = center_and_scale("Pca::fit", x, standardize)?;
        let svd = SvdSolver::factor_thin(z.as_ref())?;
        let all_sv = svd.singular_values();
        let denom = (n - 1) as f64;
        let total_variance: f64 = all_sv.iter().map(|&s| (s * s) / denom).sum();

        let u_full = svd.u();
        let v_full = svd.v();
        let mut u_k = Mat::from_fn(n, n_components, |i, j| u_full[(i, j)]);
        let mut v_k = Mat::from_fn(p, n_components, |i, j| v_full[(i, j)]);
        deterministic_sign_flip(&mut v_k, Some(&mut u_k));

        let singular_values: Vec<f64> = all_sv[..n_components].to_vec();
        let explained_variance: Vec<f64> =
            singular_values.iter().map(|&s| (s * s) / denom).collect();
        let explained_variance_ratio: Vec<f64> = explained_variance
            .iter()
            .map(|&ev| {
                if total_variance > 0.0 {
                    ev / total_variance
                } else {
                    0.0
                }
            })
            .collect();

        let scores = Mat::from_fn(n, n_components, |i, j| u_k[(i, j)] * singular_values[j]);
        let loadings = Mat::from_fn(p, n_components, |i, j| {
            v_k[(i, j)] * explained_variance[j].sqrt()
        });

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            standardize,
            mean,
            scale,
            singular_values,
            explained_variance,
            explained_variance_ratio,
            total_variance,
            components: v_k,
            scores,
            loadings,
        })
    }

    /// Project new observations $X_{\text{new}} \in \mathbb{R}^{m \times p}$ onto the principal axes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.ncols() != self.n_features` or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "Pca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("Pca::transform", x)?;
        let z = Mat::from_fn(x.nrows(), self.n_features, |i, j| {
            (x[(i, j)] - self.mean[j]) / self.scale[j]
        });
        mat_mul(z.as_ref(), self.components.as_ref())
    }

    /// Reconstruct observations in the original feature space from score matrix $T \in \mathbb{R}^{m \times K}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `scores.ncols() != self.n_components` or
    /// [`SoError::NonFiniteInput`] if `scores` contains non-finite values.
    pub fn inverse_transform(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if scores.ncols() != self.n_components {
            return Err(SoError::DimensionMismatch {
                context: "Pca::inverse_transform columns".to_owned(),
                expected: self.n_components,
                actual: scores.ncols(),
            });
        }
        validate_finite_mat("Pca::inverse_transform", scores)?;
        let z_hat = mat_mul_t(scores, self.components.as_ref())?;
        Ok(Mat::from_fn(scores.nrows(), self.n_features, |i, j| {
            z_hat[(i, j)] * self.scale[j] + self.mean[j]
        }))
    }
}

// ============================================================================
// 2. Halko–Martinsson–Tropp Randomized PCA
// ============================================================================

/// Randomized Principal Component Analysis via Halko–Martinsson–Tropp (2011)
/// randomized range finder with QR-stabilized subspace power iterations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomizedPca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of retained components $K$.
    pub n_components: usize,
    /// Training feature means $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// Approximate top-$K$ singular values of centered $X_c$.
    pub singular_values: Vec<f64>,
    /// Explained variance $\hat{\lambda}_k = \hat{\sigma}_k^2 / (n - 1)$.
    pub explained_variance: Vec<f64>,
    /// Fraction of total variance explained by each retained component.
    pub explained_variance_ratio: Vec<f64>,
    /// Exact total variance $\|X_c\|_F^2 / (n - 1)$.
    pub total_variance: f64,
    /// Orthonormal principal axes $V_K \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Principal component scores $T = X_c V_K \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// Loadings $L = V_K \operatorname{diag}(\sqrt{\hat{\lambda}_k}) \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
}

impl RandomizedPca {
    /// Fit randomized PCA using Halko–Martinsson–Tropp Algorithm 4.4.
    ///
    /// Uses Gaussian test matrix of width $l = \min(\min(n, p), K + \text{n\_oversamples})$
    /// and `n_power_iter` QR-reorthogonalized subspace iterations seeded deterministically by `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        n_oversamples: usize,
        n_power_iter: usize,
        seed: u64,
    ) -> SoResult<Self> {
        validate_data_mat("RandomizedPca::fit", x, 2, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "RandomizedPca::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }

        let (x_c, mean, _) = center_and_scale("RandomizedPca::fit", x, false)?;
        let denom = (n - 1) as f64;
        let fnorm = frobenius_norm(x_c.as_ref())?;
        let total_variance = (fnorm * fnorm) / denom;

        let l = (n_components.saturating_add(n_oversamples)).min(max_k);
        let mut rng = SoRng::seed(seed);
        let omega = Mat::from_fn(p, l, |_, _| rng.standard_normal());

        let y0 = mat_mul(x_c.as_ref(), omega.as_ref())?;
        let mut q = so_linalg::ordered_q_columns(y0.as_ref(), 0..y0.ncols(), None)?;

        for _ in 0..n_power_iter {
            let z = mat_mul(x_c.as_ref().transpose(), q.as_ref())?;
            let q_z = so_linalg::ordered_q_columns(z.as_ref(), 0..z.ncols(), None)?;
            let y = mat_mul(x_c.as_ref(), q_z.as_ref())?;
            q = so_linalg::ordered_q_columns(y.as_ref(), 0..y.ncols(), None)?;
        }

        let b = mat_mul(q.as_ref().transpose(), x_c.as_ref())?;
        let svd_b = SvdSolver::factor_thin(b.as_ref())?;
        let u_full = mat_mul(q.as_ref(), svd_b.u())?;
        let v_full = svd_b.v();
        let sv_all = svd_b.singular_values();

        let mut u_k = Mat::from_fn(n, n_components, |i, j| u_full[(i, j)]);
        let mut v_k = Mat::from_fn(p, n_components, |i, j| v_full[(i, j)]);
        deterministic_sign_flip(&mut v_k, Some(&mut u_k));

        let singular_values: Vec<f64> = sv_all[..n_components].to_vec();
        let explained_variance: Vec<f64> =
            singular_values.iter().map(|&s| (s * s) / denom).collect();
        let explained_variance_ratio: Vec<f64> = explained_variance
            .iter()
            .map(|&ev| {
                if total_variance > 0.0 {
                    ev / total_variance
                } else {
                    0.0
                }
            })
            .collect();

        let scores = Mat::from_fn(n, n_components, |i, j| u_k[(i, j)] * singular_values[j]);
        let loadings = Mat::from_fn(p, n_components, |i, j| {
            v_k[(i, j)] * explained_variance[j].sqrt()
        });

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            mean,
            singular_values,
            explained_variance,
            explained_variance_ratio,
            total_variance,
            components: v_k,
            scores,
            loadings,
        })
    }

    /// Project new centered observations onto the learned principal axes.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "RandomizedPca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("RandomizedPca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        mat_mul(xc.as_ref(), self.components.as_ref())
    }

    /// Reconstruct observations from projected scores.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn inverse_transform(&self, scores: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if scores.ncols() != self.n_components {
            return Err(SoError::DimensionMismatch {
                context: "RandomizedPca::inverse_transform columns".to_owned(),
                expected: self.n_components,
                actual: scores.ncols(),
            });
        }
        validate_finite_mat("RandomizedPca::inverse_transform", scores)?;
        let rec = mat_mul_t(scores, self.components.as_ref())?;
        Ok(Mat::from_fn(scores.nrows(), self.n_features, |i, j| {
            rec[(i, j)] + self.mean[j]
        }))
    }
}

// ============================================================================
// 3. Probabilistic PCA (Tipping & Bishop 1999)
// ============================================================================

/// Probabilistic PCA (Tipping & Bishop 1999) closed-form maximum likelihood estimator
/// for $x_i = \mu + W z_i + \varepsilon_i$, $z_i \sim \mathcal{N}(0, I_q)$,
/// $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I_p)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbabilisticPca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of observed features $p$.
    pub n_features: usize,
    /// Number of latent factors $q < p$.
    pub n_components: usize,
    /// Sample mean $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// MLE loading matrix $\hat{W} = U_q (\Lambda_q - \hat{\sigma}^2 I_q)^{1/2} \in \mathbb{R}^{p \times q}$.
    #[serde(with = "serde_mat")]
    pub w_loadings: Mat<f64>,
    /// MLE isotropic noise variance $\hat{\sigma}^2 = \frac{1}{p - q}\sum_{j=q+1}^p \lambda_j$.
    pub noise_variance: f64,
    /// Exact maximized marginal Gaussian log-likelihood $\ell(\hat{\mu}, \hat{W}, \hat{\sigma}^2)$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion ($\text{AIC} = -2\ell + 2k$).
    pub aic: f64,
    /// Bayesian Information Criterion ($\text{BIC} = -2\ell + k \ln n$).
    pub bic: f64,
    /// Posterior latent expectations $\mathbb{E}[z_i \mid x_i] \in \mathbb{R}^{n \times q}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
}

impl ProbabilisticPca {
    /// Fit Probabilistic PCA via exact Tipping–Bishop (1999) closed-form MLE.
    ///
    /// Requires $n \ge 2$, $p \ge 2$, and $1 \le q < p$ so that at least one trailing
    /// eigenvalue identifies $\hat{\sigma}^2 > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`] if the trailing
    /// residual variance $\hat{\sigma}^2$ is zero.
    pub fn fit(x: MatRef<'_, f64>, n_components: usize) -> SoResult<Self> {
        validate_data_mat("ProbabilisticPca::fit", x, 2, 2)?;
        let n = x.nrows();
        let p = x.ncols();
        if n_components == 0 || n_components >= p {
            return Err(SoError::InvalidInput(format!(
                "ProbabilisticPca::fit: n_components must be in 1..={}, got {n_components}",
                p - 1
            )));
        }

        let (x_c, mean, _) = center_and_scale("ProbabilisticPca::fit", x, false)?;
        let svd = SvdSolver::factor_thin(x_c.as_ref())?;
        let nf = n as f64;
        let sv = svd.singular_values();

        // Full descending eigenvalue spectrum of MLE covariance S_ML = (1/n) X_c^T X_c
        let mut eigvals = vec![0.0_f64; p];
        for (j, &s) in sv.iter().enumerate() {
            eigvals[j] = (s * s) / nf;
        }

        let tail_sum: f64 = eigvals[n_components..].iter().sum();
        let noise_variance = tail_sum / ((p - n_components) as f64);
        if noise_variance <= 1e-15 || !noise_variance.is_finite() {
            return Err(SoError::SingularMatrix(
                "ProbabilisticPca::fit: residual variance sigma^2 is zero (data lies in a lower-dimensional subspace)"
                    .to_owned(),
            ));
        }

        let v_full = svd.v();
        let mut u_q = Mat::from_fn(p, n_components, |i, j| {
            if j < v_full.ncols() {
                v_full[(i, j)]
            } else {
                0.0
            }
        });
        deterministic_sign_flip(&mut u_q, None);

        let w_loadings = Mat::from_fn(p, n_components, |i, j| {
            let diff = (eigvals[j] - noise_variance).max(0.0);
            u_q[(i, j)] * diff.sqrt()
        });

        // Exact marginal log-likelihood:
        // ell = -(n / 2) * (p * ln(2*pi) + ln|C| + tr(C^{-1} S_ML))
        let mut log_det_c = ((p - n_components) as f64) * noise_variance.ln();
        let mut tr_c_inv_s = (p - n_components) as f64;
        for &lam in &eigvals[..n_components] {
            let c_eig = lam.max(noise_variance);
            log_det_c += c_eig.ln();
            tr_c_inv_s += lam / c_eig;
        }
        let log_likelihood = -0.5 * nf * ((p as f64) * (2.0 * PI).ln() + log_det_c + tr_c_inv_s);

        // Effective free parameters: p (mean) + p*q - q*(q-1)/2 (W mod rotation) + 1 (sigma^2)
        let n_params = p + p * n_components - (n_components * (n_components - 1)) / 2 + 1;
        let (aic, bic) = aic_bic(log_likelihood, n_params, n);

        // Posterior latent mean: E[z | x] = M^{-1} W^T (x - mu), M = W^T W + sigma^2 I_q
        let scores = ppca_posterior_mean(x_c.as_ref(), w_loadings.as_ref(), noise_variance)?;

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            mean,
            w_loadings,
            noise_variance,
            log_likelihood,
            aic,
            bic,
            scores,
        })
    }

    /// Zero-copy low-rank-plus-diagonal marginal covariance operator
    /// $\hat{C} = \hat{W}\hat{W}^\top + \hat{\sigma}^2 I_p$.
    ///
    /// # Errors
    /// Returns [`SoError::DimensionMismatch`] for inconsistent loading dimensions or
    /// [`SoError::NonFiniteInput`] if `w_loadings` or `noise_variance` is non-finite.
    pub fn covariance_operator(&self) -> SoResult<LowRankPlusDiag<'_>> {
        let w = self.w_loadings.as_ref();
        for (axis, expected, actual) in [
            ("rows", self.n_features, w.nrows()),
            ("columns", self.n_components, w.ncols()),
        ] {
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("ProbabilisticPca::covariance_operator loading {axis}"),
                    expected,
                    actual,
                });
            }
        }
        LowRankPlusDiag::with_scalar_diag(1.0, w.transpose(), self.noise_variance)
    }

    /// Model-implied marginal covariance $\hat{C} = \hat{W}\hat{W}^\top + \hat{\sigma}^2 I_p$.
    ///
    /// # Errors
    /// Returns [`SoError::DimensionMismatch`] for inconsistent loading dimensions
    /// or a numerical error if the covariance cannot be represented in finite precision.
    pub fn covariance(&self) -> SoResult<Mat<f64>> {
        let w = self.w_loadings.as_ref();
        for (axis, expected, actual) in [
            ("rows", self.n_features, w.nrows()),
            ("columns", self.n_components, w.ncols()),
        ] {
            if actual != expected {
                return Err(SoError::DimensionMismatch {
                    context: format!("ProbabilisticPca::covariance loading {axis}"),
                    expected,
                    actual,
                });
            }
        }
        let diag = vec![self.noise_variance; self.n_features];
        let mut c = Mat::<f64>::zeros(self.n_features, self.n_features);
        let mut ws = Workspace::new();
        syrk_plus_diag_into(c.as_mut(), &diag, 1.0, w.transpose(), &mut ws)?;
        if validate_finite_mat("PPCA covariance", c.as_ref()).is_err() {
            return Err(SoError::NumericalInstability(
                "PPCA covariance outside finite range".to_owned(),
            ));
        }
        Ok(c)
    }

    /// Compute posterior latent mean $\mathbb{E}[z \mid x] = M^{-1} \hat{W}^\top (x - \hat{\mu})$
    /// for new observations `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "ProbabilisticPca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("ProbabilisticPca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        ppca_posterior_mean(xc.as_ref(), self.w_loadings.as_ref(), self.noise_variance)
    }
}

fn ppca_posterior_mean(
    x_c: MatRef<'_, f64>,
    w: MatRef<'_, f64>,
    noise_var: f64,
) -> SoResult<Mat<f64>> {
    let q = w.ncols();
    let diag = vec![noise_var; q];
    let mut m_mat = Mat::<f64>::zeros(q, q);
    let mut ws = Workspace::new();
    syrk_plus_diag_into(m_mat.as_mut(), &diag, 1.0, w, &mut ws)?;
    let chol = CholeskySolver::factor(m_mat.as_ref())?;
    let xw = mat_mul(x_c, w)?; // n x q
    let sol = chol.solve_mat(xw.as_ref().transpose())?; // q x n
    Ok(sol.as_ref().transpose().to_owned_mat())
}

// ============================================================================
// 4. Sparse PCA (Zou–Hastie–Tibshirani 2006)
// ============================================================================

/// Sparse Principal Component Analysis via Zou–Hastie–Tibshirani (2006) alternating
/// L1-penalized regression (`so_optim::solve_elastic_net_cd`) and Procrustes orthogonal updates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparsePca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of input features $p$.
    pub n_features: usize,
    /// Number of sparse components $K$.
    pub n_components: usize,
    /// L1 sparsity penalty strength $\alpha \ge 0$.
    pub alpha: f64,
    /// Training feature means $\hat{\mu} \in \mathbb{R}^p$.
    pub mean: Vec<f64>,
    /// Unit-norm sparse loading vectors $V_K \in \mathbb{R}^{p \times K}$.
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Projected scores $T = X_c V_K \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub scores: Mat<f64>,
    /// QR-decorrelated adjusted explained variance (Zou–Hastie–Tibshirani 2006, Section 3.4).
    pub adjusted_explained_variance: Vec<f64>,
    /// Fraction of total variance explained (adjusted) per component.
    pub explained_variance_ratio: Vec<f64>,
    /// Number of alternating iterations completed.
    pub iterations: usize,
    /// Whether the alternating tolerance was met before `max_iter`.
    pub converged: bool,
}

impl SparsePca {
    /// Fit Sparse PCA via alternating ElasticNet coordinate descent and SVD Procrustes updates
    /// using default outer convergence tolerance `1e-6`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_components: usize,
        alpha: f64,
        max_iter: usize,
    ) -> SoResult<Self> {
        Self::fit_with_tol(x, n_components, alpha, max_iter, 1e-6)
    }

    /// Fit Sparse PCA via alternating ElasticNet coordinate descent and SVD Procrustes updates
    /// with an explicit outer relative convergence tolerance `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::InvalidInput`], or
    /// [`SoError::NonFiniteInput`] on invalid inputs.
    pub fn fit_with_tol(
        x: MatRef<'_, f64>,
        n_components: usize,
        alpha: f64,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<Self> {
        validate_data_mat("SparsePca::fit", x, 2, 1)?;
        validate_non_negative("SparsePca::alpha", alpha)?;
        validate_positive("SparsePca::tol", tol)?;
        let n = x.nrows();
        let p = x.ncols();
        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "SparsePca::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "SparsePca::fit: max_iter must be at least 1".to_owned(),
            ));
        }

        let (x_c, mean, _) = center_and_scale("SparsePca::fit", x, false)?;
        let svd0 = SvdSolver::factor_thin(x_c.as_ref())?;
        let v0 = svd0.v();
        let mut a_mat = Mat::from_fn(p, n_components, |i, j| v0[(i, j)]);
        deterministic_sign_flip(&mut a_mat, None);

        let xtx = gram_xtx(x_c.as_ref())?;
        let mut b_mat = a_mat.clone();

        // ElasticNet formulation in solve_elastic_net_cd:
        // (1/(2n)) ||y - X beta||^2 + lambda * alpha_en * ||beta||_1 + 0.5 * lambda * (1 - alpha_en) * ||beta||_2^2
        let ridge = 1e-6_f64;
        let lambda_cd = alpha + ridge;
        let alpha_en = if lambda_cd > 0.0 {
            (alpha / lambda_cd).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cd_cfg = CoordinateDescentConfig {
            alpha: alpha_en,
            fit_intercept: false,
            non_negative: false,
            max_iter: 2_000,
            tol: (tol * 1e-2).clamp(1e-13, 1e-8),
            penalty_factors: None,
        };

        let mut converged = false;
        let mut iterations = 0usize;
        let mut y_k = vec![0.0_f64; n];
        let mut direction = vec![0.0; p];

        for iter in 0..max_iter {
            iterations = iter + 1;
            let b_prev = b_mat.clone();

            // Step 1: Update each column beta_k via L1+L2 coordinate descent on y_k = X_c a_k
            for k in 0..n_components {
                for (j, value) in direction.iter_mut().enumerate() {
                    *value = a_mat[(j, k)];
                }
                so_linalg::mat_vec_mul_into(x_c.as_ref(), &direction, &mut y_k)?;
                let en = solve_elastic_net_cd(x_c.as_ref(), &y_k, None, lambda_cd, &cd_cfg)?;
                for j in 0..p {
                    b_mat[(j, k)] = en.coef[j];
                }
            }

            // Step 2: Orthogonal Procrustes update for A = U V^T from SVD((X_c^T X_c) B)
            let xtx_b = mat_mul(xtx.as_ref(), b_mat.as_ref())?;
            if frobenius_norm(xtx_b.as_ref())? > 1e-14 {
                let svd_ab = SvdSolver::factor_thin(xtx_b.as_ref())?;
                a_mat = mat_mul_t(svd_ab.u(), svd_ab.v())?;
            }

            // Convergence check on normalized difference
            let prev_norm = frobenius_norm(b_prev.as_ref())?;
            let diff = mat_sub(b_prev.as_ref(), b_mat.as_ref())?;
            if frobenius_norm(diff.as_ref())? <= tol * prev_norm.max(1.0) {
                converged = true;
                break;
            }
        }

        // Normalize columns of B to unit L2 norm with deterministic sign convention
        let mut components = Mat::<f64>::zeros(p, n_components);
        for k in 0..n_components {
            let norm = frobenius_norm(b_mat.as_ref().col(k).map_err(so_linalg::map_error)?)?;
            if norm > 1e-14 {
                for i in 0..p {
                    components[(i, k)] = b_mat[(i, k)] / norm;
                }
            }
        }
        deterministic_sign_flip(&mut components, None);

        let scores = mat_mul(x_c.as_ref(), components.as_ref())?;

        // Zou-Hastie-Tibshirani QR-adjusted explained variance
        let denom = (n - 1) as f64;
        let fnorm = frobenius_norm(x_c.as_ref())?;
        let total_var = (fnorm * fnorm) / denom;
        let q_scores = so_linalg::ordered_q_columns(scores.as_ref(), 0..scores.ncols(), None)?;
        let r_scores = mat_mul(q_scores.as_ref().transpose(), scores.as_ref())?;
        let mut adjusted_explained_variance = vec![0.0_f64; n_components];
        let mut explained_variance_ratio = vec![0.0_f64; n_components];
        for k in 0..n_components {
            let r_kk = if k < r_scores.nrows() {
                r_scores[(k, k)]
            } else {
                0.0
            };
            let var_k = (r_kk * r_kk) / denom;
            adjusted_explained_variance[k] = var_k;
            explained_variance_ratio[k] = if total_var > 0.0 {
                var_k / total_var
            } else {
                0.0
            };
        }

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components,
            alpha,
            mean,
            components,
            scores,
            adjusted_explained_variance,
            explained_variance_ratio,
            iterations,
            converged,
        })
    }

    /// Project new observations onto the sparse components.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "SparsePca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("SparsePca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        mat_mul(xc.as_ref(), self.components.as_ref())
    }
}

// ============================================================================
// 5. Exploratory Factor Analysis (EFA: ML, PAF, MinRes + Rotations)
// ============================================================================

/// Extraction method for Exploratory Factor Analysis ([`FactorAnalysis`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorMethod {
    /// Jöreskog (1967) profiled Maximum Likelihood with Heywood-case guard.
    #[default]
    Ml,
    /// Principal Axis Factoring (iterative reduced correlation eigendecomposition).
    Paf,
    /// Harman–Jones Minimum Residual (profiled unweighted least squares on off-diagonals).
    MinRes,
}

/// Factor rotation criterion for [`FactorAnalysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorRotation {
    /// No rotation (canonical extraction orientation).
    None,
    /// Kaiser-normalized orthogonal Varimax rotation.
    #[default]
    Varimax,
    /// Hendrickson–White oblique Promax rotation ($\kappa = 4$).
    Promax,
    /// Jennrich (2002) GPA oblique Direct Quartimin / Oblimin ($\gamma = 0$).
    Oblimin,
}

/// Factor score estimation method for [`FactorAnalysis::scores`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorScoreMethod {
    /// Thomson regression factor scores $Z R^{-1} \Lambda \Phi$.
    #[default]
    Regression,
    /// Bartlett GLS unbiased factor scores $Z \Psi^{-1} \Lambda (\Lambda^\top \Psi^{-1} \Lambda)^{-1}$.
    Bartlett,
}

/// Configuration for Exploratory Factor Analysis ([`FactorAnalysis::fit_with_config`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorAnalysisConfig {
    /// Number of latent factors $m \in [1, p - 1]$.
    pub n_factors: usize,
    /// Extraction algorithm (`Ml`, `Paf`, or `MinRes`).
    pub method: FactorMethod,
    /// Factor rotation criterion (`None`, `Varimax`, `Promax`, or `Oblimin`).
    pub rotation: FactorRotation,
    /// Maximum number of extraction iterations (`>= 1`, default `400`).
    pub max_iter: usize,
    /// Convergence tolerance for ML/MinRes projected gradient or PAF communality change (default `1e-8`).
    pub tol: f64,
}

impl FactorAnalysisConfig {
    /// Create a default configuration extracting `n_factors` via ML with Varimax rotation.
    #[must_use]
    pub fn new(n_factors: usize) -> Self {
        Self {
            n_factors,
            method: FactorMethod::Ml,
            rotation: FactorRotation::Varimax,
            max_iter: 400,
            tol: 1e-8,
        }
    }
}

impl Default for FactorAnalysisConfig {
    fn default() -> Self {
        Self::new(1)
    }
}

/// Exploratory Factor Analysis fit on the standardized correlation matrix $R$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FactorAnalysis {
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Number of manifest variables $p$.
    pub n_features: usize,
    /// Number of extracted factors $m$.
    pub n_factors: usize,
    /// Extraction algorithm used.
    pub method: FactorMethod,
    /// Rotation applied to the loadings.
    pub rotation: FactorRotation,
    /// Training column means.
    pub mean: Vec<f64>,
    /// Training column standard deviations (`ddof = 1`).
    pub std_dev: Vec<f64>,
    /// Sample correlation matrix $R \in \mathbb{R}^{p \times p}$.
    #[serde(with = "serde_mat")]
    pub corr: Mat<f64>,
    /// Unrotated factor loading matrix $\Lambda_0 \in \mathbb{R}^{p \times m}$.
    #[serde(with = "serde_mat")]
    pub unrotated_loadings: Mat<f64>,
    /// Rotated pattern loading matrix $\Lambda \in \mathbb{R}^{p \times m}$.
    #[serde(with = "serde_mat")]
    pub loadings: Mat<f64>,
    /// Factor correlation matrix $\Phi \in \mathbb{R}^{m \times m}$ ($I_m$ for orthogonal rotations).
    #[serde(with = "serde_mat")]
    pub factor_corr: Mat<f64>,
    /// Communalities $h_i^2 = 1 - \psi_i \in [0, 1]$.
    pub communalities: Vec<f64>,
    /// Specific variances / uniquenesses $\psi_i \in [0.005, 1]$.
    pub uniquenesses: Vec<f64>,
    /// Sum of squared loadings per factor (diagonal of $\Phi \Lambda^\top \Lambda$ for oblique).
    pub ss_loadings: Vec<f64>,
    /// Proportion of total variance ($p$) accounted for by each factor.
    pub proportion_var: Vec<f64>,
    /// Terminal discrepancy objective ($F_{\text{ML}}$ or MinRes/PAF residual SS).
    pub objective: f64,
    /// Bartlett-corrected goodness-of-fit $\chi^2$ statistic (computed for ML when `df > 0`).
    pub chi2: Option<f64>,
    /// Degrees of freedom $\text{df} = \frac{1}{2}((p - m)^2 - p - m)$ (if $> 0$).
    pub df: Option<usize>,
    /// Goodness-of-fit $\chi^2$ p-value (when `chi2` and `df > 0` are available).
    pub p_value: Option<f64>,
    /// Whether the extraction solver converged.
    pub converged: bool,
    /// Number of optimization/PAF iterations performed.
    pub iterations: usize,
}

/// Jöreskog (1967) profiled ML discrepancy objective over uniquenesses $\psi \in [0.005, 1]^p$.
struct EfaMlObjective<'a> {
    corr: MatRef<'a, f64>,
    n_factors: usize,
}

impl EfaMlObjective<'_> {
    fn eval_scaled_eig(&self, psi: &[f64]) -> SoResult<(Vec<f64>, Mat<f64>)> {
        let p = self.corr.nrows();
        let mut inv_sqrt = vec![0.0_f64; p];
        for (i, (&pi, slot)) in psi.iter().zip(inv_sqrt.iter_mut()).enumerate() {
            if !pi.is_finite() || pi <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "EFA ML uniqueness psi[{i}] must be positive, got {pi}"
                )));
            }
            *slot = 1.0 / pi.sqrt();
        }
        let r_star = Mat::from_fn(p, p, |i, j| self.corr[(i, j)] * inv_sqrt[i] * inv_sqrt[j]);
        let eig = SymEigSolver::factor(r_star.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        // Reverse into descending order
        let mut desc_vals = vec![0.0_f64; p];
        let mut desc_vecs = Mat::<f64>::zeros(p, p);
        for k in 0..p {
            let src = p - 1 - k;
            desc_vals[k] = vals[src];
            for i in 0..p {
                desc_vecs[(i, k)] = vecs[(i, src)];
            }
        }
        Ok((desc_vals, desc_vecs))
    }
}

impl ScalarObjective for EfaMlObjective<'_> {
    fn value(&self, psi: &[f64]) -> SoResult<f64> {
        let (thetas, _) = self.eval_scaled_eig(psi)?;
        let mut f = 0.0_f64;
        for (j, &th) in thetas.iter().enumerate() {
            if th <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "EFA ML encountered non-positive eigenvalue in scaled correlation matrix"
                        .to_owned(),
                ));
            }
            let th_tilde = if j < self.n_factors { th.max(1.0) } else { 1.0 };
            let ratio = th / th_tilde;
            f += ratio - ratio.ln() - 1.0;
        }
        Ok(f.max(0.0))
    }
}

impl DiffObjective for EfaMlObjective<'_> {
    fn value_and_grad(&self, psi: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.corr.nrows();
        let (thetas, omega) = self.eval_scaled_eig(psi)?;
        let mut f = 0.0_f64;
        grad.fill(0.0);

        for (j, &th) in thetas.iter().enumerate() {
            if th <= 0.0 {
                return Err(SoError::SingularMatrix(
                    "EFA ML encountered non-positive eigenvalue in scaled correlation matrix"
                        .to_owned(),
                ));
            }
            let th_tilde = if j < self.n_factors { th.max(1.0) } else { 1.0 };
            let ratio = th / th_tilde;
            f += ratio - ratio.ln() - 1.0;
            let coeff = (th_tilde - th) / (th_tilde * th_tilde);
            if coeff != 0.0 {
                for (i, g_slot) in grad.iter_mut().enumerate().take(p) {
                    let w = omega[(i, j)];
                    *g_slot += coeff * w * w;
                }
            }
        }
        for (g, &pi) in grad.iter_mut().zip(psi.iter()) {
            *g /= pi;
        }
        Ok(f.max(0.0))
    }
}

/// Profiled Minimum Residual (MinRes) objective over uniquenesses $\psi \in [0.005, 1]^p$.
struct EfaMinResObjective<'a> {
    corr: MatRef<'a, f64>,
    n_factors: usize,
}

impl EfaMinResObjective<'_> {
    fn eval_reduced_eig(&self, psi: &[f64]) -> SoResult<(Vec<f64>, Mat<f64>)> {
        let p = self.corr.nrows();
        let reduced = Mat::from_fn(p, p, |i, j| {
            if i == j {
                self.corr[(i, j)] - psi[i]
            } else {
                self.corr[(i, j)]
            }
        });
        let eig = SymEigSolver::factor(reduced.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();
        let mut desc_vals = vec![0.0_f64; p];
        let mut desc_vecs = Mat::<f64>::zeros(p, p);
        for k in 0..p {
            let src = p - 1 - k;
            desc_vals[k] = vals[src];
            for i in 0..p {
                desc_vecs[(i, k)] = vecs[(i, src)];
            }
        }
        Ok((desc_vals, desc_vecs))
    }
}

impl ScalarObjective for EfaMinResObjective<'_> {
    fn value(&self, psi: &[f64]) -> SoResult<f64> {
        let (vals, _) = self.eval_reduced_eig(psi)?;
        let mut loss = 0.0_f64;
        for (j, &lam) in vals.iter().enumerate() {
            if j >= self.n_factors || lam < 0.0 {
                loss += 0.5 * lam * lam;
            }
        }
        Ok(loss)
    }
}

impl DiffObjective for EfaMinResObjective<'_> {
    fn value_and_grad(&self, psi: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.corr.nrows();
        let (vals, vecs) = self.eval_reduced_eig(psi)?;
        let mut loss = 0.0_f64;
        grad.fill(0.0);
        for (j, &lam) in vals.iter().enumerate() {
            if j >= self.n_factors || lam < 0.0 {
                loss += 0.5 * lam * lam;
                for (i, g_slot) in grad.iter_mut().enumerate().take(p) {
                    let u = vecs[(i, j)];
                    *g_slot -= lam * u * u;
                }
            }
        }
        Ok(loss)
    }
}

impl FactorAnalysis {
    /// Fit Exploratory Factor Analysis on observation matrix `x` ($n \times p$) with default
    /// solver iteration limit and convergence tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::InvalidInput`]
    /// if `n_factors == 0` or `n_factors >= p` or any column has zero variance,
    /// [`SoError::SingularMatrix`] if the sample correlation matrix is not SPD, or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        n_factors: usize,
        method: FactorMethod,
        rotation: FactorRotation,
    ) -> SoResult<Self> {
        let cfg = FactorAnalysisConfig {
            n_factors,
            method,
            rotation,
            max_iter: if method == FactorMethod::Paf {
                300
            } else {
                400
            },
            tol: 1e-8,
        };
        Self::fit_with_config(x, &cfg)
    }

    /// Fit Exploratory Factor Analysis on observation matrix `x` ($n \times p$) honoring explicit
    /// extraction `max_iter` and `tol` from [`FactorAnalysisConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`] if $n \le p$, [`SoError::InvalidInput`]
    /// if `n_factors` is out of range, `max_iter == 0`, `tol <= 0`, or any column has zero variance,
    /// [`SoError::SingularMatrix`] if the sample correlation matrix is not SPD, or
    /// [`SoError::NonFiniteInput`] if `x` or `tol` contains non-finite values.
    pub fn fit_with_config(x: MatRef<'_, f64>, config: &FactorAnalysisConfig) -> SoResult<Self> {
        validate_data_mat("FactorAnalysis::fit", x, 3, 2)?;
        let n = x.nrows();
        let p = x.ncols();
        let n_factors = config.n_factors;
        let method = config.method;
        let rotation = config.rotation;
        if n <= p {
            return Err(SoError::InsufficientObservations {
                context: "FactorAnalysis::fit (need n > p)".to_owned(),
                required: p + 1,
                actual: n,
            });
        }
        if n_factors == 0 || n_factors >= p {
            return Err(SoError::InvalidInput(format!(
                "FactorAnalysis::fit: n_factors must be in 1..={}, got {n_factors}",
                p - 1
            )));
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FactorAnalysis::fit_with_config: max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FactorAnalysisConfig::tol", config.tol)?;

        let (_, mean, std_dev) = center_and_scale("FactorAnalysis::fit", x, true)?;
        let corr = corr_matrix(x)?;
        let chol_r = CholeskySolver::factor(corr.as_ref())?;
        let r_inv = chol_r.inverse()?;

        // SMC initial uniquenesses: psi_i = max(0.005, 1 / (R^{-1})_{ii})
        let heywood_lo = 0.005_f64;
        let psi_init: Vec<f64> = (0..p)
            .map(|i| {
                let d = r_inv[(i, i)];
                if d.is_finite() && d > 1.0 {
                    (1.0 / d).clamp(heywood_lo, 0.995)
                } else {
                    0.5
                }
            })
            .collect();

        let (unrotated_raw, uniquenesses, objective, converged, iterations) = match method {
            FactorMethod::Ml => extract_efa_ml(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
            FactorMethod::Paf => extract_efa_paf(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
            FactorMethod::MinRes => extract_efa_minres(
                corr.as_ref(),
                n_factors,
                &psi_init,
                heywood_lo,
                config.max_iter,
                config.tol,
            )?,
        };

        let mut unrotated_loadings = unrotated_raw;
        deterministic_sign_flip(&mut unrotated_loadings, None);

        let (mut loadings, mut factor_corr) = if n_factors == 1 {
            (unrotated_loadings.clone(), Mat::<f64>::identity(1, 1))
        } else {
            match rotation {
                FactorRotation::None => (
                    unrotated_loadings.clone(),
                    Mat::<f64>::identity(n_factors, n_factors),
                ),
                FactorRotation::Varimax => (
                    varimax_rotate(unrotated_loadings.as_ref())?,
                    Mat::<f64>::identity(n_factors, n_factors),
                ),
                FactorRotation::Promax => promax_rotate(unrotated_loadings.as_ref(), 4.0)?,
                FactorRotation::Oblimin => oblimin_quartimin_rotate(unrotated_loadings.as_ref())?,
            }
        };

        // Order factors by descending variance accounted for, preserving L Phi L^T invariance
        order_and_orient_factors(&mut loadings, &mut factor_corr)?;

        let communalities: Vec<f64> = uniquenesses
            .iter()
            .map(|&u| (1.0 - u).clamp(0.0, 1.0))
            .collect();

        // Variance explained per factor: diagonal of (L^T L) * Phi (for orthogonal Phi = I, sum of squares)
        let ltl = gram_xtx(loadings.as_ref())?;
        let ltl_phi = mat_mul(ltl.as_ref(), factor_corr.as_ref())?;
        let ss_loadings: Vec<f64> = (0..n_factors).map(|k| ltl_phi[(k, k)].max(0.0)).collect();
        let proportion_var: Vec<f64> = ss_loadings.iter().map(|&s| s / (p as f64)).collect();

        // Bartlett-corrected chi-square goodness of fit (exact for ML when df > 0)
        let df_signed =
            ((p as isize - n_factors as isize).pow(2) - p as isize - n_factors as isize) / 2;
        let (df, chi2, p_value) = if df_signed > 0 {
            let df_u = df_signed as usize;
            if method == FactorMethod::Ml {
                let bartlett = (n as f64)
                    - 1.0
                    - (2.0 * (p as f64) + 5.0) / 6.0
                    - 2.0 * (n_factors as f64) / 3.0;
                let stat = (bartlett.max(1.0) * objective).max(0.0);
                let pval = ChiSquared::new(df_u as f64)?.sf(stat);
                (Some(df_u), Some(stat), Some(pval))
            } else {
                (Some(df_u), None, None)
            }
        } else {
            (None, None, None)
        };

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_factors,
            method,
            rotation,
            mean,
            std_dev,
            corr,
            unrotated_loadings,
            loadings,
            factor_corr,
            communalities,
            uniquenesses,
            ss_loadings,
            proportion_var,
            objective,
            chi2,
            df,
            p_value,
            converged,
            iterations,
        })
    }

    /// Estimate factor scores for observations `x` using Regression (Thomson) or Bartlett (GLS) weights.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`], [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn scores(
        &self,
        x: MatRef<'_, f64>,
        score_method: FactorScoreMethod,
    ) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "FactorAnalysis::scores columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("FactorAnalysis::scores", x)?;
        let z = Mat::from_fn(x.nrows(), self.n_features, |i, j| {
            (x[(i, j)] - self.mean[j]) / self.std_dev[j]
        });

        let weights = match score_method {
            FactorScoreMethod::Regression => {
                // W = R^{-1} L Phi
                let chol_r = CholeskySolver::factor(self.corr.as_ref())?;
                let l_phi = mat_mul(self.loadings.as_ref(), self.factor_corr.as_ref())?;
                chol_r.solve_mat(l_phi.as_ref())?
            }
            FactorScoreMethod::Bartlett => {
                // W = Psi^{-1} L (L^T Psi^{-1} L)^{-1}
                let p = self.n_features;
                let m = self.n_factors;
                let psi_inv_l =
                    Mat::from_fn(p, m, |i, j| self.loadings[(i, j)] / self.uniquenesses[i]);
                let gram = mat_mul(self.loadings.as_ref().transpose(), psi_inv_l.as_ref())?;
                let gram_inv = invert_symmetric_safe(gram.as_ref())?;
                mat_mul(psi_inv_l.as_ref(), gram_inv.as_ref())?
            }
        };

        mat_mul(z.as_ref(), weights.as_ref())
    }
}

type EfaExtractOutput = (Mat<f64>, Vec<f64>, f64, bool, usize);

fn extract_efa_ml(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let obj = EfaMlObjective { corr, n_factors };
    let bounds = Bounds::uniform(p, Some(heywood_lo), Some(1.0))?;
    let cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: (tol * 1e-5).clamp(1e-15, tol),
            x_tol: (tol * 1e-4).clamp(1e-15, tol),
        },
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(&obj, psi_init, &bounds, &cfg)?;
    let psi = res.x;
    let (thetas, omega) = obj.eval_scaled_eig(&psi)?;
    let loadings = Mat::from_fn(p, n_factors, |i, j| {
        psi[i].sqrt() * omega[(i, j)] * (thetas[j] - 1.0).max(0.0).sqrt()
    });
    Ok((loadings, psi, res.value, res.converged, res.iterations))
}

fn extract_efa_paf(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let mut h2: Vec<f64> = psi_init
        .iter()
        .map(|&u| (1.0 - u).clamp(0.0, 1.0 - heywood_lo))
        .collect();
    let mut loadings = Mat::<f64>::zeros(p, n_factors);
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..max_iter {
        iterations = iter + 1;
        let reduced = Mat::from_fn(p, p, |i, j| if i == j { h2[i] } else { corr[(i, j)] });
        let eig = SymEigSolver::factor(reduced.as_ref())?;
        let vals = eig.eigenvalues();
        let vecs = eig.eigenvectors();

        for k in 0..n_factors {
            let src = p - 1 - k;
            let s = vals[src].max(0.0).sqrt();
            for i in 0..p {
                loadings[(i, k)] = vecs[(i, src)] * s;
            }
        }

        let mut max_diff = 0.0_f64;
        for (i, slot) in h2.iter_mut().enumerate() {
            let rows = loadings.as_ref().transpose();
            let new_h2 = so_linalg::column_dot(rows, i, rows, i)?;
            let clamped = new_h2.clamp(0.0, 1.0 - heywood_lo);
            max_diff = max_diff.max((clamped - *slot).abs());
            *slot = clamped;
        }
        if max_diff < tol {
            converged = true;
            break;
        }
    }

    let psi: Vec<f64> = h2
        .iter()
        .map(|&c| (1.0 - c).clamp(heywood_lo, 1.0))
        .collect();
    let repro = mat_mul_t(loadings.as_ref(), loadings.as_ref())?;
    let mut off_ss = 0.0_f64;
    for j in 0..p {
        for i in (j + 1)..p {
            let d = corr[(i, j)] - repro[(i, j)];
            off_ss += d * d;
        }
    }
    Ok((loadings, psi, off_ss, converged, iterations))
}

fn extract_efa_minres(
    corr: MatRef<'_, f64>,
    n_factors: usize,
    psi_init: &[f64],
    heywood_lo: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<EfaExtractOutput> {
    let p = corr.nrows();
    let obj = EfaMinResObjective { corr, n_factors };
    let bounds = Bounds::uniform(p, Some(heywood_lo), Some(1.0))?;
    let cfg = LbfgsConfig {
        optim: OptimConfig {
            max_iter,
            grad_tol: tol,
            f_tol: (tol * 1e-5).clamp(1e-15, tol),
            x_tol: (tol * 1e-4).clamp(1e-15, tol),
        },
        ..LbfgsConfig::default()
    };
    let res = minimize_lbfgs_b(&obj, psi_init, &bounds, &cfg)?;
    let psi = res.x;
    let (vals, vecs) = obj.eval_reduced_eig(&psi)?;
    let loadings = Mat::from_fn(p, n_factors, |i, j| vecs[(i, j)] * vals[j].max(0.0).sqrt());
    Ok((loadings, psi, res.value, res.converged, res.iterations))
}

/// Kaiser-normalized orthogonal Varimax rotation via SVD Procrustes iterations.
fn varimax_rotate(loadings: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let p = loadings.nrows();
    let m = loadings.ncols();
    let mut row_norms = vec![1.0_f64; p];
    for (i, slot) in row_norms.iter_mut().enumerate() {
        let nrm = frobenius_norm(loadings.row(i).map_err(so_linalg::map_error)?)?;
        *slot = if nrm > 1e-12 { nrm } else { 1.0 };
    }

    let a = Mat::from_fn(p, m, |i, j| loadings[(i, j)] / row_norms[i]);
    let mut rot = Mat::<f64>::identity(m, m);
    let mut d_prev = 0.0_f64;

    for _ in 0..500 {
        let b = mat_mul(a.as_ref(), rot.as_ref())?;
        let mut col_mean_sq = vec![0.0_f64; m];
        for (k, slot) in col_mean_sq.iter_mut().enumerate() {
            let acc = so_linalg::column_dot(b.as_ref(), k, b.as_ref(), k)?;
            *slot = acc / (p as f64);
        }
        let g = Mat::from_fn(p, m, |i, k| {
            let v = b[(i, k)];
            v * (v * v - col_mean_sq[k])
        });
        let at_g = mat_mul(a.as_ref().transpose(), g.as_ref())?;
        let Ok(svd) = SvdSolver::factor_thin(at_g.as_ref()) else {
            break;
        };
        rot = mat_mul_t(svd.u(), svd.v())?;
        let d: f64 = svd.singular_values().iter().sum();
        if (d - d_prev).abs() <= 1e-10 * d.max(1.0) {
            break;
        }
        d_prev = d;
    }

    let rotated_norm = mat_mul(a.as_ref(), rot.as_ref())?;
    Ok(Mat::from_fn(p, m, |i, j| {
        rotated_norm[(i, j)] * row_norms[i]
    }))
}

/// Hendrickson–White oblique Promax rotation matching R `stats::promax`.
fn promax_rotate(loadings: MatRef<'_, f64>, power: f64) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let b = varimax_rotate(loadings)?;
    let p = b.nrows();
    let m = b.ncols();

    // Target Q_{ij} = |B_{ij}|^{power - 1} * B_{ij}
    let q = Mat::from_fn(p, m, |i, j| {
        let v = b[(i, j)];
        v * v.abs().powf(power - 1.0)
    });

    // Procrustes regression U = (B^T B)^{-1} B^T Q
    let btb = gram_xtx(b.as_ref())?;
    let btq = mat_mul(b.as_ref().transpose(), q.as_ref())?;
    let btb_inv = invert_symmetric_safe(btb.as_ref())?;
    let u0 = mat_mul(btb_inv.as_ref(), btq.as_ref())?;

    // Normalize columns of U so Phi = (U^T U)^{-1} has unit diagonal
    let utu = gram_xtx(u0.as_ref())?;
    let utu_inv = invert_symmetric_safe(utu.as_ref())?;
    let d_diag: Vec<f64> = (0..m).map(|k| utu_inv[(k, k)].max(1e-12).sqrt()).collect();

    let u = Mat::from_fn(m, m, |i, j| u0[(i, j)] * d_diag[j]);
    let pattern = mat_mul(b.as_ref(), u.as_ref())?;
    let mut phi = Mat::from_fn(m, m, |i, j| {
        if i == j {
            1.0
        } else {
            (utu_inv[(i, j)] / (d_diag[i] * d_diag[j])).clamp(-0.999_999, 0.999_999)
        }
    });
    symmetrize(&mut phi)?;
    Ok((pattern, phi))
}

/// Jennrich (2002) Gradient Projection Algorithm for oblique Direct Quartimin / Oblimin ($\gamma = 0$).
fn oblimin_quartimin_rotate(loadings: MatRef<'_, f64>) -> SoResult<(Mat<f64>, Mat<f64>)> {
    let p = loadings.nrows();
    let m = loadings.ncols();

    let eval_quartimin = |t_mat: MatRef<'_, f64>| -> SoResult<(f64, Mat<f64>, Mat<f64>)> {
        let lu = LuSolver::factor(t_mat)?;
        let t_inv = lu.inverse()?;
        let l = mat_mul_t(loadings, t_inv.as_ref())?; // L = A (T^{-1})^T
        let l2 = Mat::from_fn(p, m, |i, j| l[(i, j)] * l[(i, j)]);
        // (L^2) N where N = 1 1^T - I_m => row_sum(L^2) - L^2_{ik}
        let mut row_sums = vec![0.0_f64; p];
        for (i, slot) in row_sums.iter_mut().enumerate() {
            let mut s = 0.0_f64;
            for k in 0..m {
                s += l2[(i, k)];
            }
            *slot = s;
        }
        let mut obj = 0.0_f64;
        let g_l = Mat::from_fn(p, m, |i, k| {
            let other = row_sums[i] - l2[(i, k)];
            obj += 0.25 * l2[(i, k)] * other;
            l[(i, k)] * other
        });
        // G_T = -(L^T G_L T^{-1})^T
        let lt_gl = mat_mul(l.as_ref().transpose(), g_l.as_ref())?;
        let prod = mat_mul(lt_gl.as_ref(), t_inv.as_ref())?;
        let g_t = Mat::from_fn(m, m, |i, j| -prod[(j, i)]);
        Ok((obj, g_t, l))
    };

    let mut t_mat = Mat::<f64>::identity(m, m);
    let (mut f_val, mut g_t, mut l_cur) = eval_quartimin(t_mat.as_ref())?;
    let mut step = 1.0_f64;

    for _ in 0..500 {
        // Tangent-space projection onto oblique manifold (unit-norm columns of T)
        let mut proj = Mat::<f64>::zeros(m, m);
        for j in 0..m {
            let dot_tg = so_linalg::column_dot(t_mat.as_ref(), j, g_t.as_ref(), j)?;
            for i in 0..m {
                proj[(i, j)] = g_t[(i, j)] - dot_tg * t_mat[(i, j)];
            }
        }
        let grad_norm = frobenius_norm(proj.as_ref())?;
        if grad_norm < 1e-7 {
            break;
        }
        let grad_sq = grad_norm * grad_norm;

        let mut alpha = (2.0 * step).min(1.0);
        let mut accepted = false;
        for _ in 0..30 {
            let mut t_try = t_mat.clone();
            mat_axpy_in_place(-alpha, proj.as_ref(), t_try.as_mut())?;
            for j in 0..m {
                let nrm = frobenius_norm(t_try.as_ref().col(j).map_err(map_error)?)?.max(1e-12);
                for i in 0..m {
                    t_try[(i, j)] /= nrm;
                }
            }
            if let Ok((f_try, g_try, l_try)) = eval_quartimin(t_try.as_ref())
                && f_try <= f_val - 1e-4 * alpha * grad_sq
            {
                t_mat = t_try;
                f_val = f_try;
                g_t = g_try;
                l_cur = l_try;
                step = alpha;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    let mut phi = gram_xtx(t_mat.as_ref())?;
    for i in 0..m {
        phi[(i, i)] = 1.0;
    }
    symmetrize(&mut phi)?;
    Ok((l_cur, phi))
}

/// Sort factors by descending sum of squared loadings and enforce deterministic column signs,
/// transforming both `loadings` and `factor_corr` consistently so $\Lambda \Phi \Lambda^\top$ is invariant.
fn order_and_orient_factors(loadings: &mut Mat<f64>, factor_corr: &mut Mat<f64>) -> SoResult<()> {
    let p = loadings.nrows();
    let m = loadings.ncols();

    let mut order: Vec<usize> = (0..m).collect();
    let ss: Vec<f64> = (0..m)
        .map(|k| so_linalg::column_dot(loadings.as_ref(), k, loadings.as_ref(), k))
        .collect::<SoResult<_>>()?;
    order.sort_by(|&a, &b| ss[b].total_cmp(&ss[a]).then_with(|| a.cmp(&b)));

    let mut l_sorted = Mat::from_fn(p, m, |i, j| loadings[(i, order[j])]);
    let mut phi_sorted = Mat::from_fn(m, m, |i, j| factor_corr[(order[i], order[j])]);

    let mut signs = vec![1.0_f64; m];
    for (k, slot) in signs.iter_mut().enumerate() {
        let mut max_abs = 0.0_f64;
        let mut s = 1.0_f64;
        for i in 0..p {
            let v = l_sorted[(i, k)];
            if v.abs() > max_abs {
                max_abs = v.abs();
                s = if v < 0.0 { -1.0 } else { 1.0 };
            }
        }
        *slot = s;
        if s < 0.0 {
            for i in 0..p {
                l_sorted[(i, k)] = -l_sorted[(i, k)];
            }
        }
    }
    for j in 0..m {
        for i in 0..m {
            phi_sorted[(i, j)] *= signs[i] * signs[j];
        }
    }
    symmetrize(&mut phi_sorted)?;
    *loadings = l_sorted;
    *factor_corr = phi_sorted;
    Ok(())
}

// ============================================================================
// 6. Regularized Canonical Correlation Analysis (CCA)
// ============================================================================

/// Sequential Wilks' $\Lambda$ Rao $F$-test for canonical dimensions $k \dots m$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalTest {
    /// Zero-based starting canonical dimension $k$.
    pub dimension: usize,
    /// Canonical correlation $r_k \in [0, 1]$ for this dimension.
    pub correlation: f64,
    /// Sequential Wilks' $\Lambda_k = \prod_{j=k}^{m-1} (1 - r_j^2)$.
    pub wilks_lambda: f64,
    /// Rao's approximate $F$ statistic.
    pub f_stat: f64,
    /// Numerator degrees of freedom.
    pub df1: f64,
    /// Denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail $F$-distribution p-value.
    pub p_value: f64,
}

/// Canonical Correlation Analysis & Regularized CCA via whitened SVD with Wilks' $\Lambda$ Rao $F$-tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cca {
    /// Number of paired observations $n$.
    pub n_obs: usize,
    /// Number of variables $p_x$ in block $X$.
    pub n_features_x: usize,
    /// Number of variables $p_y$ in block $Y$.
    pub n_features_y: usize,
    /// Number of retained canonical components $K$.
    pub n_components: usize,
    /// Ridge regularization added to $S_{xx}$.
    pub reg_x: f64,
    /// Ridge regularization added to $S_{yy}$.
    pub reg_y: f64,
    /// Training means of $X$.
    pub x_mean: Vec<f64>,
    /// Training means of $Y$.
    pub y_mean: Vec<f64>,
    /// Retained canonical correlations $r_1 \ge \dots \ge r_K \ge 0$.
    pub correlations: Vec<f64>,
    /// Full vector of canonical correlations across all $m = \min(p_x, p_y)$ dimensions.
    pub all_correlations: Vec<f64>,
    /// Canonical weight matrix $A \in \mathbb{R}^{p_x \times K}$ satisfying $A^\top S_{xx} A = I_K$.
    #[serde(with = "serde_mat")]
    pub x_weights: Mat<f64>,
    /// Canonical weight matrix $B \in \mathbb{R}^{p_y \times K}$ satisfying $B^\top S_{yy} B = I_K$.
    #[serde(with = "serde_mat")]
    pub y_weights: Mat<f64>,
    /// Canonical variates $U = X_c A \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub x_scores: Mat<f64>,
    /// Canonical variates $V = Y_c B \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub y_scores: Mat<f64>,
    /// Sequential Wilks' $\Lambda$ Rao $F$-tests for $H_0: \rho_k = \dots = \rho_m = 0$.
    pub wilks_tests: Vec<CanonicalTest>,
}

impl Cca {
    /// Fit Canonical Correlation Analysis (or Regularized CCA when `reg_x > 0` or `reg_y > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.nrows() != y.nrows()`,
    /// [`SoError::InsufficientObservations`] if $n < 3$, [`SoError::InvalidInput`] on
    /// invalid `n_components` or negative regularization, [`SoError::SingularMatrix`] if
    /// $S_{xx} + \text{reg}_x I$ or $S_{yy} + \text{reg}_y I$ is not SPD, or
    /// [`SoError::NonFiniteInput`] on non-finite values.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
        n_components: usize,
        reg_x: f64,
        reg_y: f64,
    ) -> SoResult<Self> {
        validate_data_mat("Cca::fit x", x, 3, 1)?;
        validate_data_mat("Cca::fit y", y, 3, 1)?;
        if x.nrows() != y.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "Cca::fit row counts".to_owned(),
                expected: x.nrows(),
                actual: y.nrows(),
            });
        }
        validate_non_negative("Cca::reg_x", reg_x)?;
        validate_non_negative("Cca::reg_y", reg_y)?;

        let n = x.nrows();
        let px = x.ncols();
        let py = y.ncols();
        let m = px.min(py);
        if n_components == 0 || n_components > m {
            return Err(SoError::InvalidInput(format!(
                "Cca::fit: n_components must be in 1..={m}, got {n_components}"
            )));
        }

        let (x_c, x_mean, _) = center_and_scale("Cca::fit x", x, false)?;
        let (y_c, y_mean, _) = center_and_scale("Cca::fit y", y, false)?;
        if reg_x == 0.0 && (n - 1 < px || crate::utils::equilibrated_col_rank(x_c.as_ref())? < px) {
            return Err(SoError::SingularMatrix(format!(
                "Cca::fit: centered X is rank-deficient with reg_x = 0 (n - 1 = {}, px = {px})",
                n - 1
            )));
        }
        if reg_y == 0.0 && (n - 1 < py || crate::utils::equilibrated_col_rank(y_c.as_ref())? < py) {
            return Err(SoError::SingularMatrix(format!(
                "Cca::fit: centered Y is rank-deficient with reg_y = 0 (n - 1 = {}, py = {py})",
                n - 1
            )));
        }
        let inv_df = 1.0 / ((n - 1) as f64);

        let mut s_xx = gram_xtx(x_c.as_ref())?;
        let mut s_yy = gram_xtx(y_c.as_ref())?;
        let mut s_xy = mat_mul(x_c.as_ref().transpose(), y_c.as_ref())?;
        mat_scal_in_place(inv_df, s_xx.as_mut())?;
        for j in 0..px {
            s_xx[(j, j)] += reg_x;
        }
        mat_scal_in_place(inv_df, s_yy.as_mut())?;
        for j in 0..py {
            s_yy[(j, j)] += reg_y;
        }
        mat_scal_in_place(inv_df, s_xy.as_mut())?;

        let chol_x = CholeskySolver::factor(s_xx.as_ref())?;
        let chol_y = CholeskySolver::factor(s_yy.as_ref())?;

        // Whitened cross-covariance K = L_x^{-1} S_{xy} L_y^{-T}
        let lx_inv_sxy = chol_x.solve_lower_mat(s_xy.as_ref())?; // px x py
        let k_t = chol_y.solve_lower_mat(lx_inv_sxy.as_ref().transpose())?; // py x px

        let svd = SvdSolver::factor_thin(k_t.as_ref().transpose())?;
        let all_correlations: Vec<f64> = svd
            .singular_values()
            .iter()
            .map(|&s| s.clamp(0.0, 1.0))
            .collect();
        let correlations = all_correlations[..n_components].to_vec();

        let u_k = Mat::from_fn(px, n_components, |i, j| svd.u()[(i, j)]);
        let v_k = Mat::from_fn(py, n_components, |i, j| svd.v()[(i, j)]);

        // Canonical weights: L_x^T A = U_k, L_y^T B = V_k
        let mut x_weights = chol_x.solve_upper_t_mat(u_k.as_ref())?;
        let mut y_weights = chol_y.solve_upper_t_mat(v_k.as_ref())?;
        deterministic_sign_flip(&mut x_weights, Some(&mut y_weights));

        let x_scores = mat_mul(x_c.as_ref(), x_weights.as_ref())?;
        let y_scores = mat_mul(y_c.as_ref(), y_weights.as_ref())?;

        // Sequential Wilks' Lambda Rao F-tests (matching R CCP::p.asym / SAS PROC CANCORR)
        let mut wilks_tests = Vec::with_capacity(m);
        let w_base = (n as f64) - 1.0 - 0.5 * ((px + py + 1) as f64);
        for k in 0..m {
            let mut lambda = 1.0_f64;
            for &r in &all_correlations[k..m] {
                lambda *= (1.0 - r * r).max(0.0);
            }
            let p_k = (px - k) as f64;
            let q_k = (py - k) as f64;
            let df1 = p_k * q_k;
            let s_denom = p_k * p_k + q_k * q_k - 5.0;
            let s = if s_denom > 0.0 {
                ((p_k * p_k * q_k * q_k - 4.0) / s_denom).sqrt()
            } else {
                1.0
            };
            let df2 = w_base * s - 0.5 * df1 + 1.0;
            let (f_stat, df2_out, p_value) = if df2 > 0.0 {
                if lambda <= 1e-300 {
                    (f64::INFINITY, df2, 0.0)
                } else {
                    let lam_root = lambda.powf(1.0 / s);
                    let f_val = ((1.0 - lam_root) / lam_root) * (df2 / df1);
                    let pval = FisherF::new(df1, df2)?.sf(f_val.max(0.0));
                    (f_val.max(0.0), df2, pval)
                }
            } else if lambda <= 1e-300 {
                (f64::INFINITY, 0.0, 0.0)
            } else {
                // Small-n regularized fallback: Bartlett asymptotic chi-squared test (no NaN)
                let bartlett = (-w_base.max(1.0) * lambda.ln()).max(0.0);
                let pval = ChiSquared::new(df1)?.sf(bartlett).clamp(0.0, 1.0);
                (bartlett, 0.0, pval)
            };
            wilks_tests.push(CanonicalTest {
                dimension: k,
                correlation: all_correlations[k],
                wilks_lambda: lambda,
                f_stat,
                df1,
                df2: df2_out,
                p_value,
            });
        }

        Ok(Self {
            n_obs: n,
            n_features_x: px,
            n_features_y: py,
            n_components,
            reg_x,
            reg_y,
            x_mean,
            y_mean,
            correlations,
            all_correlations,
            x_weights,
            y_weights,
            x_scores,
            y_scores,
            wilks_tests,
        })
    }

    /// Transform paired new observations `(x, y)` into canonical variate scores `(U, V)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`].
    pub fn transform(
        &self,
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
    ) -> SoResult<(Mat<f64>, Mat<f64>)> {
        if x.nrows() != y.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform rows".to_owned(),
                expected: x.nrows(),
                actual: y.nrows(),
            });
        }
        if x.ncols() != self.n_features_x {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform x columns".to_owned(),
                expected: self.n_features_x,
                actual: x.ncols(),
            });
        }
        if y.ncols() != self.n_features_y {
            return Err(SoError::DimensionMismatch {
                context: "Cca::transform y columns".to_owned(),
                expected: self.n_features_y,
                actual: y.ncols(),
            });
        }
        validate_finite_mat("Cca::transform x", x)?;
        validate_finite_mat("Cca::transform y", y)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features_x, |i, j| {
            x[(i, j)] - self.x_mean[j]
        });
        let yc = Mat::from_fn(y.nrows(), self.n_features_y, |i, j| {
            y[(i, j)] - self.y_mean[j]
        });
        Ok((
            mat_mul(xc.as_ref(), self.x_weights.as_ref())?,
            mat_mul(yc.as_ref(), self.y_weights.as_ref())?,
        ))
    }
}
