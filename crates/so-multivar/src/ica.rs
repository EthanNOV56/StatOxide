//! Independent Component Analysis (`FastIca`) via the Hyvärinen & Oja (1999, 2000)
//! fixed-point negentropy maximization algorithm, matching `sklearn.decomposition.FastICA`.
//!
//! Supports both symmetric parallel (`IcaAlgorithm::Parallel`) and component-wise
//! deflation (`IcaAlgorithm::Deflation`) unmixing with `Logcosh`, `Exp`, and `Cube`
//! contrast nonlinearities, unit-variance SVD whitening, and deterministic RNG seeding.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng, validate_positive};
use so_linalg::{
    Mat, MatRef, SvdSolver, SymEigSolver, dot, l2_norm, map_error, mat_mul, mat_mul_t,
    mat_vec_mul_into, mat_vec_update, scal, validate_finite_mat,
};

use crate::utils::{column_means_and_stds, serde_mat, validate_data_mat};

/// FastICA estimation algorithm (matching `sklearn.decomposition.FastICA`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IcaAlgorithm {
    /// Symmetric parallel update with symmetric decorrelation $W \leftarrow (W W^\top)^{-1/2} W$ (default).
    #[default]
    Parallel,
    /// Sequential deflation update with Gram–Schmidt orthogonalization.
    Deflation,
}

/// Negentropy contrast nonlinearity $G(u)$ (with $g = G'$ and $g' = G''$).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IcaFun {
    /// Log-cosh contrast: $g(u) = \tanh(\alpha u)$, $g'(u) = \alpha (1 - \tanh^2(\alpha u))$.
    #[default]
    Logcosh,
    /// Exponential contrast: $g(u) = u e^{-u^2 / 2}$, $g'(u) = (1 - u^2) e^{-u^2 / 2}$.
    Exp,
    /// Cubic (kurtosis) contrast: $g(u) = u^3$, $g'(u) = 3 u^2$.
    Cube,
}

/// Configuration for [`FastIca::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FastIcaConfig {
    /// Number of independent components to extract (`None` extracts $\min(n, p)$).
    pub n_components: Option<usize>,
    /// Unmixing algorithm (`Parallel` or `Deflation`).
    pub algorithm: IcaAlgorithm,
    /// Contrast nonlinearity (`Logcosh`, `Exp`, or `Cube`).
    pub fun: IcaFun,
    /// Shape parameter $\alpha \in [1.0, 2.0]$ for `IcaFun::Logcosh` (default `1.0`).
    pub fun_alpha: f64,
    /// Center and apply unit-variance SVD whitening prior to FastICA (default `true`).
    pub whiten: bool,
    /// Maximum number of FastICA fixed-point iterations (default `200`).
    pub max_iter: usize,
    /// Convergence tolerance on $\max_i |\,|w_i^{\text{new}} \cdot w_i^{\text{old}}| - 1\,|$ (default `1e-4`).
    pub tol: f64,
    /// Deterministic RNG seed for initial orthogonal unmixing matrix $W_0$ (default `42`).
    pub seed: u64,
}

impl Default for FastIcaConfig {
    fn default() -> Self {
        Self {
            n_components: None,
            algorithm: IcaAlgorithm::Parallel,
            fun: IcaFun::Logcosh,
            fun_alpha: 1.0,
            whiten: true,
            max_iter: 200,
            tol: 1e-4,
            seed: 42,
        }
    }
}

impl FastIcaConfig {
    fn validate(&self, n: usize, p: usize) -> SoResult<usize> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "FastIcaConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("FastIcaConfig::tol", self.tol)?;
        if !self.fun_alpha.is_finite() {
            return Err(SoError::NonFiniteInput {
                name: "FastIcaConfig::fun_alpha".to_owned(),
                index: 0,
            });
        }
        if self.fun == IcaFun::Logcosh && !(1.0..=2.0).contains(&self.fun_alpha) {
            return Err(SoError::InvalidInput(format!(
                "FastIcaConfig::fun_alpha for Logcosh must lie in [1.0, 2.0], got {}",
                self.fun_alpha
            )));
        }

        let max_k = n.min(p);
        let k = self.n_components.unwrap_or(max_k);
        if k == 0 || k > max_k {
            return Err(SoError::InvalidInput(format!(
                "FastIcaConfig::n_components must be in 1..={max_k}, got {k}"
            )));
        }
        if !self.whiten && k != p {
            return Err(SoError::InvalidInput(format!(
                "FastIca with whiten = false requires n_components ({k}) == n_features ({p})"
            )));
        }
        Ok(k)
    }
}

/// Fitted FastICA model (matching `sklearn.decomposition.FastICA`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastIca {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of observed features $p$.
    pub n_features: usize,
    /// Number of extracted independent components $K$.
    pub n_components: usize,
    /// Algorithm used (`Parallel` or `Deflation`).
    pub algorithm: IcaAlgorithm,
    /// Contrast nonlinearity used (`Logcosh`, `Exp`, or `Cube`).
    pub fun: IcaFun,
    /// Whether centering & unit-variance whitening were applied.
    pub whiten: bool,
    /// Feature means $\hat{\mu} \in \mathbb{R}^p$ (zeros when `!whiten`).
    pub mean: Vec<f64>,
    /// Whitening matrix $K_{\text{whiten}} \in \mathbb{R}^{K \times p}$ ($I_p$ when `!whiten`).
    #[serde(with = "serde_mat")]
    pub whitening: Mat<f64>,
    /// Orthogonal unmixing matrix in whitened space $W \in \mathbb{R}^{K \times K}$ ($W W^\top = I_K$).
    #[serde(with = "serde_mat")]
    pub unmixing: Mat<f64>,
    /// Full linear unmixing matrix $U = W K_{\text{whiten}} \in \mathbb{R}^{K \times p}$ (`components_`).
    #[serde(with = "serde_mat")]
    pub components: Mat<f64>,
    /// Estimated mixing matrix $A \in \mathbb{R}^{p \times K}$ satisfying $X \approx S A^\top + \mathbf{1}\mu^\top$ (`mixing_`).
    #[serde(with = "serde_mat")]
    pub mixing: Mat<f64>,
    /// Recovered unit-variance independent sources $S \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub sources: Mat<f64>,
    /// Number of iterations performed (maximum across components for `Deflation`).
    pub iterations: usize,
    /// Whether convergence tolerance was satisfied before `max_iter`.
    pub converged: bool,
}

/// Evaluate contrast first and second derivatives $(g(u), g'(u))$.
#[inline]
fn eval_contrast(fun: IcaFun, alpha: f64, u: f64) -> (f64, f64) {
    match fun {
        IcaFun::Logcosh => {
            let t = (alpha * u).tanh();
            (t, alpha * (1.0 - t * t))
        }
        IcaFun::Exp => {
            let e = (-0.5 * u * u).exp();
            (u * e, (1.0 - u * u) * e)
        }
        IcaFun::Cube => (u * u * u, 3.0 * u * u),
    }
}

/// Symmetric decorrelation $W \leftarrow (W W^\top)^{-1/2} W$ via symmetric eigendecomposition.
fn sym_decorrelation(w: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let k = w.nrows();
    let wwt = mat_mul_t(w, w)?;
    let eig = SymEigSolver::factor(wwt.as_ref())?;
    let vals = eig.eigenvalues();
    let vecs = eig.eigenvectors();

    let scales: Vec<_> = vals.iter().map(|&v| 1.0 / v.max(1e-15).sqrt()).collect();
    let scaled = Mat::from_fn(k, k, |i, j| vecs[(i, j)] * scales[j]);
    let inv_sqrt = mat_mul_t(vecs, scaled.as_ref())?;
    mat_mul(inv_sqrt.as_ref(), w)
}

/// Parallel (symmetric) FastICA iteration on whitened $X_1 \in \mathbb{R}^{K \times n}$.
fn run_fastica_parallel(
    x1: MatRef<'_, f64>,
    w_init: Mat<f64>,
    fun: IcaFun,
    fun_alpha: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<(Mat<f64>, usize, bool)> {
    let k = x1.nrows();
    let n = x1.ncols();
    let inv_n = 1.0 / (n as f64);

    let mut w = sym_decorrelation(w_init.as_ref())?;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 0..max_iter {
        iterations = iter + 1;
        let wx = mat_mul(w.as_ref(), x1)?; // K x n

        let mut g_mat = Mat::<f64>::zeros(k, n);
        let mut g_prime_mean = vec![0.0_f64; k];
        for (i, gp_slot) in g_prime_mean.iter_mut().enumerate() {
            let mut gp_sum = 0.0_f64;
            for t in 0..n {
                let (gv, gpv) = eval_contrast(fun, fun_alpha, wx[(i, t)]);
                g_mat[(i, t)] = gv;
                gp_sum += gpv;
            }
            *gp_slot = gp_sum * inv_n;
        }

        // W_new = (1/n) g(W X_1) X_1^T - diag(mean(g'(W X_1))) W
        let gx1t = mat_mul_t(g_mat.as_ref(), x1)?; // K x K
        let w_cand = Mat::from_fn(k, k, |i, j| {
            gx1t[(i, j)] * inv_n - g_prime_mean[i] * w[(i, j)]
        });
        let w_new = sym_decorrelation(w_cand.as_ref())?;

        // Convergence criterion: max_i | |w_new[i] . w[i]| - 1 | < tol
        let mut lim = 0.0_f64;
        for i in 0..k {
            let dot_val =
                so_linalg::column_dot(w_new.as_ref().transpose(), i, w.as_ref().transpose(), i)?;
            lim = lim.max((dot_val.abs() - 1.0).abs());
        }
        w = w_new;
        if lim < tol {
            converged = true;
            break;
        }
    }

    Ok((w, iterations, converged))
}

/// Deflationary (component-wise) FastICA iteration on whitened $X_1 \in \mathbb{R}^{K \times n}$.
fn run_fastica_deflation(
    x1: MatRef<'_, f64>,
    w_init: Mat<f64>,
    fun: IcaFun,
    fun_alpha: f64,
    max_iter: usize,
    tol: f64,
) -> SoResult<(Mat<f64>, usize, bool)> {
    let k = x1.nrows();
    let n = x1.ncols();
    let inv_n = 1.0 / (n as f64);

    let mut w_all = Mat::<f64>::zeros(k, k);
    let mut projected = vec![0.; n];
    let mut w_next = vec![0.; k];
    let mut gs_dots = vec![0.; k];
    let mut all_converged = true;
    let mut max_iters_used = 0usize;

    for comp in 0..k {
        let mut w_cur: Vec<f64> = (0..k).map(|j| w_init[(comp, j)]).collect();
        // Orthogonalize initial vector against previous components and normalize.
        if comp > 0 {
            let w_prev = w_all.as_ref().subrows(0, comp).map_err(map_error)?;
            let dots = &mut gs_dots[..comp];
            mat_vec_mul_into(w_prev, &w_cur, dots)?;
            mat_vec_update(1.0, &mut w_cur, -1.0, w_prev.transpose(), dots)?;
        }
        let init_norm = l2_norm(&w_cur);
        if init_norm <= 1e-15 {
            return Err(SoError::SingularMatrix(
                "FastICA deflation initial vector collapsed to zero".to_owned(),
            ));
        }
        scal(1.0 / init_norm, &mut w_cur);

        let mut comp_converged = false;
        let mut comp_iters = 0usize;

        for iter in 0..max_iter {
            comp_iters = iter + 1;
            mat_vec_mul_into(x1.transpose(), &w_cur, &mut projected)?;
            let mut gp_sum = 0.0_f64;
            for u in &mut projected {
                let (gv, gpv) = eval_contrast(fun, fun_alpha, *u);
                *u = gv;
                gp_sum += gpv;
            }
            mat_vec_mul_into(x1, &projected, &mut w_next)?;
            let gp_mean = gp_sum * inv_n;
            for (j, slot) in w_next.iter_mut().enumerate() {
                *slot = (*slot) * inv_n - gp_mean * w_cur[j];
            }

            // Gram-Schmidt orthogonalization against previously extracted components.
            if comp > 0 {
                let w_prev = w_all.as_ref().subrows(0, comp).map_err(map_error)?;
                let dots = &mut gs_dots[..comp];
                mat_vec_mul_into(w_prev, &w_next, dots)?;
                mat_vec_update(1.0, &mut w_next, -1.0, w_prev.transpose(), dots)?;
            }

            let norm = l2_norm(&w_next);
            if !norm.is_finite() || norm <= 1e-15 {
                return Err(SoError::NumericalInstability(format!(
                    "FastICA deflation component {comp} collapsed to zero norm"
                )));
            }
            scal(1.0 / norm, &mut w_next);

            let dot_cur = dot(&w_next, &w_cur)?;
            let dist = (dot_cur.abs() - 1.0).abs();
            std::mem::swap(&mut w_cur, &mut w_next);

            if dist < tol {
                comp_converged = true;
                break;
            }
        }

        if !comp_converged {
            all_converged = false;
        }
        max_iters_used = max_iters_used.max(comp_iters);
        for (j, &wj) in w_cur.iter().enumerate() {
            w_all[(comp, j)] = wj;
        }
    }

    Ok((w_all, max_iters_used, all_converged))
}

impl FastIca {
    /// Fit FastICA on observation matrix `x` ($n \times p$) using [`FastIcaConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid configuration, non-finite inputs, fewer than 2 observations,
    /// rank-deficient input matrix when whitening, or numerical collapse during deflation.
    pub fn fit(x: MatRef<'_, f64>, config: &FastIcaConfig) -> SoResult<Self> {
        validate_data_mat("FastIca::fit", x, 2, 1)?;
        let n = x.nrows();
        let p = x.ncols();
        let k = config.validate(n, p)?;

        let (mean, whitening, x1, mixing_factor_from_w) = if config.whiten {
            let (means, _) = column_means_and_stds(x, 0);
            let xc = Mat::from_fn(n, p, |i, j| x[(i, j)] - means[j]);
            let svd = SvdSolver::factor_thin(xc.as_ref())?;
            let sv = svd.singular_values();
            let s_max = sv.first().copied().unwrap_or(0.0);
            if s_max <= 1e-15 || !s_max.is_finite() {
                return Err(SoError::SingularMatrix(
                    "FastIca::fit: centered data matrix has zero variance".to_owned(),
                ));
            }
            let thresh = 1e-12 * s_max;
            for (idx, &s) in sv.iter().enumerate().take(k) {
                if s <= thresh || !s.is_finite() {
                    return Err(SoError::SingularMatrix(format!(
                        "FastIca::fit: data rank is less than n_components={k} (singular value {idx} = {s:.3e})"
                    )));
                }
            }

            let sqrt_n = (n as f64).sqrt();
            let inv_sqrt_n = 1.0 / sqrt_n;
            let u_svd = svd.u();
            let v_svd = svd.v();

            // Unit-variance whitening matrix K_whiten = sqrt(n) * Sigma_k^{-1} * V_k^T (k x p).
            let k_whiten = Mat::from_fn(k, p, |row, col| (sqrt_n / sv[row]) * v_svd[(col, row)]);
            // Whitened data X_1 = K_whiten * X_c^T = sqrt(n) * U_k^T (k x n), with (1/n) X_1 X_1^T = I_k.
            let x1 = Mat::from_fn(k, n, |row, col| sqrt_n * u_svd[(col, row)]);
            // Precompute V_k * Sigma_k / sqrt(n) (p x k) so mixing A = (V_k Sigma_k / sqrt(n)) W^T.
            let mix_base = Mat::from_fn(p, k, |row, col| inv_sqrt_n * v_svd[(row, col)] * sv[col]);
            (means, k_whiten, x1, Some(mix_base))
        } else {
            let means = vec![0.0_f64; p];
            let k_whiten = Mat::<f64>::identity(k, p);
            let x1 = Mat::from_fn(k, n, |row, col| x[(col, row)]);
            (means, k_whiten, x1, None)
        };

        let mut rng = SoRng::seed(config.seed);
        let w_init = Mat::from_fn(k, k, |_, _| rng.standard_normal());

        let (unmixing, iterations, converged) = match config.algorithm {
            IcaAlgorithm::Parallel => run_fastica_parallel(
                x1.as_ref(),
                w_init,
                config.fun,
                config.fun_alpha,
                config.max_iter,
                config.tol,
            )?,
            IcaAlgorithm::Deflation => run_fastica_deflation(
                x1.as_ref(),
                w_init,
                config.fun,
                config.fun_alpha,
                config.max_iter,
                config.tol,
            )?,
        };

        // Full unmixing U = W * K_whiten (k x p), sources S = (W * X_1)^T (n x k),
        // mixing A = (V_k Sigma_k / sqrt(n)) W^T (or W^T when !whiten).
        let components = mat_mul(unmixing.as_ref(), whitening.as_ref())?;
        let s_t = mat_mul(unmixing.as_ref(), x1.as_ref())?; // k x n
        let sources = Mat::from_fn(n, k, |i, j| s_t[(j, i)]);
        let mixing = match mixing_factor_from_w {
            Some(mix_base) => mat_mul_t(mix_base.as_ref(), unmixing.as_ref())?,
            None => Mat::from_fn(p, k, |i, j| unmixing[(j, i)]),
        };

        Ok(Self {
            n_obs: n,
            n_features: p,
            n_components: k,
            algorithm: config.algorithm,
            fun: config.fun,
            whiten: config.whiten,
            mean,
            whitening,
            unmixing,
            components,
            mixing,
            sources,
            iterations,
            converged,
        })
    }

    /// Recover independent component sources $S_{\text{new}} = (X_{\text{new}} - \mathbf{1}\hat{\mu}^\top) U^\top$
    /// for new observations `x` ($m \times p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x.ncols() != self.n_features` or
    /// [`SoError::NonFiniteInput`] if `x` contains non-finite entries.
    pub fn transform(&self, x: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x.ncols() != self.n_features {
            return Err(SoError::DimensionMismatch {
                context: "FastIca::transform columns".to_owned(),
                expected: self.n_features,
                actual: x.ncols(),
            });
        }
        validate_finite_mat("FastIca::transform", x)?;
        let xc = Mat::from_fn(x.nrows(), self.n_features, |i, j| x[(i, j)] - self.mean[j]);
        mat_mul_t(xc.as_ref(), self.components.as_ref())
    }

    /// Reconstruct observations in the original feature space from source matrix `sources` ($m \times K$):
    /// $\hat{X} = S A^\top + \mathbf{1}\hat{\mu}^\top$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `sources.ncols() != self.n_components` or
    /// [`SoError::NonFiniteInput`] if `sources` contains non-finite entries.
    pub fn inverse_transform(&self, sources: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if sources.ncols() != self.n_components {
            return Err(SoError::DimensionMismatch {
                context: "FastIca::inverse_transform columns".to_owned(),
                expected: self.n_components,
                actual: sources.ncols(),
            });
        }
        validate_finite_mat("FastIca::inverse_transform", sources)?;
        let rec = mat_mul_t(sources, self.mixing.as_ref())?;
        Ok(Mat::from_fn(sources.nrows(), self.n_features, |i, j| {
            rec[(i, j)] + self.mean[j]
        }))
    }
}

#[cfg(test)]
mod ica_internal_tests {
    use super::*;

    #[test]
    fn sym_decorrelation_preserves_full_rank_at_tiny_eigenvalue() -> SoResult<()> {
        // W = diag(1.0, 1.0, 1e-9) => W W^T has lambda_min = 1e-18 (would be zeroed out and
        // collapse rank if SymEigSolver::inv_sqrt_psd were used instead of the 1e-15 clamp).
        let w =
            so_linalg::mat_from_row_major(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-9], 3, 3)?;
        let dec = sym_decorrelation(w.as_ref())?;
        let svd = SvdSolver::factor_thin(dec.as_ref())?;
        let sv = svd.singular_values();
        assert_eq!(sv.len(), 3);
        assert!(
            sv[2] > 0.0 && sv[2].is_finite(),
            "sym_decorrelation collapsed rank at lambda_min = 1e-18: sv = {sv:?}"
        );
        // Expected diagonal entry: (1e-15)^{-1/2} * 1e-9 = sqrt(1e15) * 1e-9 = sqrt(1e-3) > 1e-2.
        assert!(
            (sv[2] - 1e-9 / 1e-15_f64.sqrt()).abs() <= 1e-12,
            "unexpected smallest singular value {}",
            sv[2]
        );
        Ok(())
    }
}
