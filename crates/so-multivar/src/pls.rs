//! Partial Least Squares Regression (`PlsRegression`) via the NIPALS Mode-A algorithm
//! with regression deflation, achieving full numerical parity (`< 1e-12`) with
//! `sklearn.cross_decomposition.PLSRegression`.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_linalg::{Mat, MatRef, SvdSolver, mat_mul, mat_mul_t, validate_finite_mat};

use crate::utils::{column_means_and_stds, serde_mat, validate_data_mat};

/// Fitted Partial Least Squares (PLS2 / PLS1) regression model computed via NIPALS.
///
/// Models $X \in \mathbb{R}^{n \times p}$ and $Y \in \mathbb{R}^{n \times q}$ through
/// $K$ latent score components $T = \tilde{X} R_x$ such that
/// $\hat{\tilde{Y}} = T Q^\top = \tilde{X} R_x Q^\top$, matching
/// `sklearn.cross_decomposition.PLSRegression` to machine precision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlsRegression {
    /// Number of training observations $n$.
    pub n_obs: usize,
    /// Number of predictor features $p$.
    pub n_features_x: usize,
    /// Number of target responses $q$.
    pub n_features_y: usize,
    /// Number of requested/retained PLS components $K$.
    pub n_components: usize,
    /// Whether `x` and `y` were standardized by sample standard deviation (`ddof = 1`).
    pub scale: bool,
    /// Training predictor column means $\bar{x} \in \mathbb{R}^p$.
    pub x_mean: Vec<f64>,
    /// Training predictor scales (`ddof = 1` sample SD when `scale`, `1.0` otherwise or for constant columns).
    pub x_std: Vec<f64>,
    /// Training response column means $\bar{y} \in \mathbb{R}^q$.
    pub y_mean: Vec<f64>,
    /// Training response scales (`ddof = 1` sample SD when `scale`, `1.0` otherwise or for constant columns).
    pub y_std: Vec<f64>,
    /// $X$ weight vectors $W \in \mathbb{R}^{p \times K}$ (columns are unit-norm NIPALS weights).
    #[serde(with = "serde_mat")]
    pub x_weights: Mat<f64>,
    /// $Y$ weight vectors $C \in \mathbb{R}^{q \times K}$ (unnormalized Mode-A regression weights).
    #[serde(with = "serde_mat")]
    pub y_weights: Mat<f64>,
    /// $X$ loading vectors $P \in \mathbb{R}^{p \times K}$ ($p_k = X_k^\top t_k / \|t_k\|^2$).
    #[serde(with = "serde_mat")]
    pub x_loadings: Mat<f64>,
    /// $Y$ loading vectors $Q \in \mathbb{R}^{q \times K}$ ($q_k = Y_k^\top t_k / \|t_k\|^2$).
    #[serde(with = "serde_mat")]
    pub y_loadings: Mat<f64>,
    /// $X$ latent scores $T \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub x_scores: Mat<f64>,
    /// $Y$ latent scores $U \in \mathbb{R}^{n \times K}$.
    #[serde(with = "serde_mat")]
    pub y_scores: Mat<f64>,
    /// Direct projection matrix $R_x = W (P^\top W)^+ \in \mathbb{R}^{p \times K}$ mapping standardized $X$ to $T$.
    #[serde(with = "serde_mat")]
    pub x_rotations: Mat<f64>,
    /// Direct projection matrix $R_y = C (Q^\top C)^+ \in \mathbb{R}^{q \times K}$ mapping standardized $Y$ to $U$.
    #[serde(with = "serde_mat")]
    pub y_rotations: Mat<f64>,
    /// Regression coefficients in standardized space $B_{\text{scaled}} = R_x Q^\top \in \mathbb{R}^{p \times q}$.
    #[serde(with = "serde_mat")]
    pub coef_scaled: Mat<f64>,
    /// Regression coefficients in original $(X, Y)$ units $B \in \mathbb{R}^{p \times q}$ satisfying $\hat{Y} = X B + \mathbf{1} \text{intercept}^\top$.
    #[serde(with = "serde_mat")]
    pub coef: Mat<f64>,
    /// Regression intercepts in original $Y$ units (length $q$).
    pub intercept: Vec<f64>,
    /// Number of NIPALS inner iterations executed per component.
    pub n_iter: Vec<usize>,
}

impl PlsRegression {
    /// Fit a Partial Least Squares regression model using NIPALS Mode-A with regression deflation.
    ///
    /// Matches `sklearn.cross_decomposition.PLSRegression(n_components, scale, max_iter, tol)`
    /// to `< 1e-12` on both univariate ($q = 1$) and multivariate ($q > 1$) responses.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs have non-finite entries, mismatched row counts, fewer than
    /// 2 observations, `n_components == 0` or `n_components > min(n, p)`, `max_iter == 0`, or
    /// `tol <= 0`.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: MatRef<'_, f64>,
        n_components: usize,
        scale: bool,
        max_iter: usize,
        tol: f64,
    ) -> SoResult<Self> {
        validate_data_mat("PlsRegression::fit x", x, 2, 1)?;
        validate_data_mat("PlsRegression::fit y", y, 2, 1)?;
        if x.nrows() != y.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "PlsRegression::fit row counts".to_owned(),
                expected: x.nrows(),
                actual: y.nrows(),
            });
        }
        let n = x.nrows();
        let p = x.ncols();
        let q = y.ncols();
        let max_k = n.min(p);
        if n_components == 0 || n_components > max_k {
            return Err(SoError::InvalidInput(format!(
                "PlsRegression::fit: n_components must be in 1..={max_k}, got {n_components}"
            )));
        }
        if max_iter == 0 {
            return Err(SoError::InvalidInput(
                "PlsRegression::fit: max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("PlsRegression::tol", tol)?;

        let (x_mean, x_raw_std) = column_means_and_stds(x, 1);
        let (y_mean, y_raw_std) = column_means_and_stds(y, 1);

        // Match sklearn `_center_scale_xy`: ddof = 1 when `scale`, replacing zero std with 1.0.
        let x_std: Vec<f64> = if scale {
            x_raw_std
                .iter()
                .map(|&s| if s > 0.0 && s.is_finite() { s } else { 1.0 })
                .collect()
        } else {
            vec![1.0; p]
        };
        let y_std: Vec<f64> = if scale {
            y_raw_std
                .iter()
                .map(|&s| if s > 0.0 && s.is_finite() { s } else { 1.0 })
                .collect()
        } else {
            vec![1.0; q]
        };

        let mut xk = Mat::from_fn(n, p, |i, j| (x[(i, j)] - x_mean[j]) / x_std[j]);
        let mut yk = Mat::from_fn(n, q, |i, j| (y[(i, j)] - y_mean[j]) / y_std[j]);

        let mut x_weights = Mat::<f64>::zeros(p, n_components);
        let mut y_weights = Mat::<f64>::zeros(q, n_components);
        let mut x_loadings = Mat::<f64>::zeros(p, n_components);
        let mut y_loadings = Mat::<f64>::zeros(q, n_components);
        let mut x_scores = Mat::<f64>::zeros(n, n_components);
        let mut y_scores = Mat::<f64>::zeros(n, n_components);
        let mut n_iter = Vec::with_capacity(n_components);

        let eps = f64::EPSILON;

        for k in 0..n_components {
            // Select first non-zero column of residual Y_k to initialize y_score u.
            let mut init_col = None;
            for j in 0..q {
                let mut col_abs = 0.0_f64;
                for i in 0..n {
                    col_abs += yk[(i, j)].abs();
                }
                if col_abs > eps {
                    init_col = Some(j);
                    break;
                }
            }
            let Some(y_col) = init_col else {
                n_iter.push(0);
                break;
            };

            let mut u: Vec<f64> = (0..n).map(|i| yk[(i, y_col)]).collect();
            let mut w = vec![0.0_f64; p];
            let mut w_old = vec![100.0_f64; p];
            let mut t_vec = vec![0.0_f64; n];
            let mut c = vec![0.0_f64; q];
            let mut iters_used = 0usize;

            for iter in 0..max_iter {
                iters_used = iter + 1;

                // Step 1: w = X_k^T u / (u^T u), normalized to unit L2 norm.
                let u_sq: f64 = u.iter().map(|&v| v * v).sum();
                if u_sq <= 1e-300 {
                    w.fill(0.0);
                    break;
                }
                for (j, w_slot) in w.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (i, &ui) in u.iter().enumerate() {
                        acc += xk[(i, j)] * ui;
                    }
                    *w_slot = acc / u_sq;
                }
                let w_norm = w.iter().map(|&v| v * v).sum::<f64>().sqrt() + eps;
                for v in &mut w {
                    *v /= w_norm;
                }

                // Step 2: x_score t = X_k w.
                let mut t_sq = 0.0_f64;
                for (i, t_slot) in t_vec.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (j, &wj) in w.iter().enumerate() {
                        acc += xk[(i, j)] * wj;
                    }
                    *t_slot = acc;
                    t_sq += acc * acc;
                }
                if t_sq <= 1e-300 {
                    break;
                }

                // Step 3: Mode-A unnormalized y_weights c = Y_k^T t / (t^T t).
                let mut c_sq = 0.0_f64;
                for (j, c_slot) in c.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (i, &ti) in t_vec.iter().enumerate() {
                        acc += yk[(i, j)] * ti;
                    }
                    let val = acc / t_sq;
                    *c_slot = val;
                    c_sq += val * val;
                }

                // Step 4: y_score u = Y_k c / (c^T c + eps).
                let c_denom = c_sq + eps;
                for (i, u_slot) in u.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (j, &cj) in c.iter().enumerate() {
                        acc += yk[(i, j)] * cj;
                    }
                    *u_slot = acc / c_denom;
                }

                // Convergence check on ||w - w_old||_2 (single step is exact when q == 1).
                let diff_sq: f64 = w
                    .iter()
                    .zip(w_old.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                if diff_sq.sqrt() < tol || q == 1 {
                    break;
                }
                w_old.copy_from_slice(&w);
            }
            n_iter.push(iters_used);

            // Deterministic sign convention matching sklearn `svd_flip(x_weights, y_weights)`:
            // largest-magnitude entry of x_weights is non-negative.
            let mut max_abs = 0.0_f64;
            let mut sign = 1.0_f64;
            for &wj in &w {
                let a = wj.abs();
                if a > max_abs {
                    max_abs = a;
                    sign = if wj < 0.0 { -1.0 } else { 1.0 };
                }
            }
            if sign < 0.0 {
                for v in &mut w {
                    *v = -*v;
                }
                for v in &mut t_vec {
                    *v = -*v;
                }
                for v in &mut c {
                    *v = -*v;
                }
                for v in &mut u {
                    *v = -*v;
                }
            }

            let t_sq: f64 = t_vec.iter().map(|&v| v * v).sum();
            if t_sq <= 1e-300 {
                break;
            }

            // Compute X and Y loadings and apply regression deflation:
            //   p_k = X_k^T t_k / (t_k^T t_k),   q_k = Y_k^T t_k / (t_k^T t_k)
            let mut p_vec = vec![0.0_f64; p];
            for (j, p_slot) in p_vec.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (i, &ti) in t_vec.iter().enumerate() {
                    acc += xk[(i, j)] * ti;
                }
                *p_slot = acc / t_sq;
            }

            let mut q_vec = vec![0.0_f64; q];
            for (j, q_slot) in q_vec.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (i, &ti) in t_vec.iter().enumerate() {
                    acc += yk[(i, j)] * ti;
                }
                *q_slot = acc / t_sq;
            }

            // Deflate X_k and Y_k on x_scores t_k.
            for (j, &pj) in p_vec.iter().enumerate() {
                for (i, &ti) in t_vec.iter().enumerate() {
                    xk[(i, j)] -= ti * pj;
                }
            }
            for (j, &qj) in q_vec.iter().enumerate() {
                for (i, &ti) in t_vec.iter().enumerate() {
                    yk[(i, j)] -= ti * qj;
                }
            }

            for (j, (&wj, &pj)) in w.iter().zip(p_vec.iter()).enumerate() {
                x_weights[(j, k)] = wj;
                x_loadings[(j, k)] = pj;
            }
            for (j, (&cj, &qj)) in c.iter().zip(q_vec.iter()).enumerate() {
                y_weights[(j, k)] = cj;
                y_loadings[(j, k)] = qj;
            }
            for (i, (&ti, &ui)) in t_vec.iter().zip(u.iter()).enumerate() {
                x_scores[(i, k)] = ti;
                y_scores[(i, k)] = ui;
            }
        }

        // Rotations: R_x = W (P^T W)^+, R_y = C (Q^T C)^+ (matching sklearn `pinv2`).
        let ptw = mat_mul(x_loadings.as_ref().transpose(), x_weights.as_ref())?;
        let ptw_pinv = SvdSolver::factor_thin(ptw.as_ref())?.pinv(None)?;
        let x_rotations = mat_mul(x_weights.as_ref(), ptw_pinv.as_ref())?;

        let qtc = mat_mul(y_loadings.as_ref().transpose(), y_weights.as_ref())?;
        let qtc_pinv = SvdSolver::factor_thin(qtc.as_ref())?.pinv(None)?;
        let y_rotations = mat_mul(y_weights.as_ref(), qtc_pinv.as_ref())?;

        // Standardized coefficients B_scaled = R_x Q^T (p x q) and original-scale B, intercept.
        let coef_scaled = mat_mul_t(x_rotations.as_ref(), y_loadings.as_ref())?;
        let coef = Mat::from_fn(p, q, |i, j| coef_scaled[(i, j)] * (y_std[j] / x_std[i]));
        let mut intercept = vec![0.0_f64; q];
        for (m, int_slot) in intercept.iter_mut().enumerate() {
            let mut shift = 0.0_f64;
            for (j, &xm) in x_mean.iter().enumerate() {
                shift += xm * coef[(j, m)];
            }
            *int_slot = y_mean[m] - shift;
        }

        Ok(Self {
            n_obs: n,
            n_features_x: p,
            n_features_y: q,
            n_components,
            scale,
            x_mean,
            x_std,
            y_mean,
            y_std,
            x_weights,
            y_weights,
            x_loadings,
            y_loadings,
            x_scores,
            y_scores,
            x_rotations,
            y_rotations,
            coef_scaled,
            coef,
            intercept,
            n_iter,
        })
    }

    /// Project new predictor observations $X_{\text{new}} \in \mathbb{R}^{m \times p}$ onto the
    /// $K$-dimensional PLS latent score subspace $T_{\text{new}} = \tilde{X}_{\text{new}} R_x$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != self.n_features_x` or
    /// [`SoError::NonFiniteInput`] if `x_new` contains non-finite values.
    pub fn transform(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x_new.ncols() != self.n_features_x {
            return Err(SoError::DimensionMismatch {
                context: "PlsRegression::transform columns".to_owned(),
                expected: self.n_features_x,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("PlsRegression::transform", x_new)?;
        let x_scaled = Mat::from_fn(x_new.nrows(), self.n_features_x, |i, j| {
            (x_new[(i, j)] - self.x_mean[j]) / self.x_std[j]
        });
        mat_mul(x_scaled.as_ref(), self.x_rotations.as_ref())
    }

    /// Project new response observations $Y_{\text{new}} \in \mathbb{R}^{m \times q}$ onto the
    /// $Y$ latent score subspace $U_{\text{new}} = \tilde{Y}_{\text{new}} R_y$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `y_new.ncols() != self.n_features_y` or
    /// [`SoError::NonFiniteInput`] if `y_new` contains non-finite values.
    pub fn transform_y(&self, y_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if y_new.ncols() != self.n_features_y {
            return Err(SoError::DimensionMismatch {
                context: "PlsRegression::transform_y columns".to_owned(),
                expected: self.n_features_y,
                actual: y_new.ncols(),
            });
        }
        validate_finite_mat("PlsRegression::transform_y", y_new)?;
        let y_scaled = Mat::from_fn(y_new.nrows(), self.n_features_y, |i, j| {
            (y_new[(i, j)] - self.y_mean[j]) / self.y_std[j]
        });
        mat_mul(y_scaled.as_ref(), self.y_rotations.as_ref())
    }

    /// Predict responses $\hat{Y}_{\text{new}} \in \mathbb{R}^{m \times q}$ for new predictor
    /// matrix `x_new` ($m \times p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `x_new.ncols() != self.n_features_x` or
    /// [`SoError::NonFiniteInput`] if `x_new` contains non-finite values.
    pub fn predict(&self, x_new: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
        if x_new.ncols() != self.n_features_x {
            return Err(SoError::DimensionMismatch {
                context: "PlsRegression::predict columns".to_owned(),
                expected: self.n_features_x,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("PlsRegression::predict", x_new)?;
        let x_scaled = Mat::from_fn(x_new.nrows(), self.n_features_x, |i, j| {
            (x_new[(i, j)] - self.x_mean[j]) / self.x_std[j]
        });
        let y_hat_scaled = mat_mul(x_scaled.as_ref(), self.coef_scaled.as_ref())?;
        Ok(Mat::from_fn(x_new.nrows(), self.n_features_y, |i, j| {
            y_hat_scaled[(i, j)] * self.y_std[j] + self.y_mean[j]
        }))
    }
}
