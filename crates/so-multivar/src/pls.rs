//! Partial Least Squares Regression (`PlsRegression`) via the NIPALS Mode-A algorithm
//! with regression deflation, achieving full numerical parity (`< 1e-12`) with
//! `sklearn.cross_decomposition.PLSRegression`.

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_positive};
use so_linalg::{
    Mat, MatRef, SvdSolver, ger_into, l2_norm, mat_mul, mat_mul_t, mat_vec_mul, mat_vec_mul_into,
    scal, validate_finite_mat,
};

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
            let mut w_diff = vec![0.0_f64; p];
            let mut t_vec = vec![0.0_f64; n];
            let mut c = vec![0.0_f64; q];
            let mut iters_used = 0usize;

            for iter in 0..max_iter {
                iters_used = iter + 1;

                // Step 1: w = X_k^T u / (u^T u), normalized to unit L2 norm.
                let u_norm = l2_norm(&u);
                let u_sq = u_norm * u_norm;
                if u_sq <= 1e-300 {
                    w.fill(0.0);
                    break;
                }
                mat_vec_mul_into(xk.as_ref().transpose(), &u, &mut w)?;
                scal(1.0 / u_sq, &mut w);
                let w_norm = l2_norm(&w) + eps;
                scal(1.0 / w_norm, &mut w);

                // Step 2: x_score t = X_k w.
                mat_vec_mul_into(xk.as_ref(), &w, &mut t_vec)?;
                let t_norm = l2_norm(&t_vec);
                let t_sq = t_norm * t_norm;
                if t_sq <= 1e-300 {
                    break;
                }

                // Step 3: Mode-A unnormalized y_weights c = Y_k^T t / (t^T t).
                mat_vec_mul_into(yk.as_ref().transpose(), &t_vec, &mut c)?;
                scal(1.0 / t_sq, &mut c);
                let c_norm = l2_norm(&c);
                let c_sq = c_norm * c_norm;

                // Step 4: y_score u = Y_k c / (c^T c + eps).
                let c_denom = c_sq + eps;
                mat_vec_mul_into(yk.as_ref(), &c, &mut u)?;
                scal(1.0 / c_denom, &mut u);

                // Convergence check on ||w - w_old||_2 (single step is exact when q == 1).
                for ((d, &a), &b) in w_diff.iter_mut().zip(w.iter()).zip(w_old.iter()) {
                    *d = a - b;
                }
                if l2_norm(&w_diff) < tol || q == 1 {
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
                scal(-1.0, &mut w);
                scal(-1.0, &mut t_vec);
                scal(-1.0, &mut c);
                scal(-1.0, &mut u);
            }

            let t_norm = l2_norm(&t_vec);
            let t_sq = t_norm * t_norm;
            if t_sq <= 1e-300 {
                break;
            }

            // Compute X and Y loadings and apply regression deflation:
            //   p_k = X_k^T t_k / (t_k^T t_k),   q_k = Y_k^T t_k / (t_k^T t_k)
            let mut p_vec = vec![0.0_f64; p];
            mat_vec_mul_into(xk.as_ref().transpose(), &t_vec, &mut p_vec)?;
            scal(1.0 / t_sq, &mut p_vec);

            let mut q_vec = vec![0.0_f64; q];
            mat_vec_mul_into(yk.as_ref().transpose(), &t_vec, &mut q_vec)?;
            scal(1.0 / t_sq, &mut q_vec);

            // Deflate X_k and Y_k on x_scores t_k via BLAS-2 rank-1 updates.
            ger_into(-1.0, &t_vec, &p_vec, xk.as_mut())?;
            ger_into(-1.0, &t_vec, &q_vec, yk.as_mut())?;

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
        let shift = mat_vec_mul(coef.as_ref().transpose(), &x_mean)?;
        let intercept: Vec<f64> = y_mean
            .iter()
            .zip(shift.iter())
            .map(|(&ym, &sh)| ym - sh)
            .collect();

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

#[cfg(test)]
mod tests {
    use super::*;
    use so_linalg::{CholeskySolver, mat_ref_col_major, mat_ref_row_major, mat_to_row_major};

    fn make_pls_dataset(n: usize, p: usize, q: usize, offset: usize) -> (Mat<f64>, Mat<f64>) {
        let x = Mat::from_fn(n, p, |i, j| {
            let t = (i + offset + 1) as f64;
            let k = (j + 1) as f64;
            (0.23 * t * k).sin() + 0.6 * (0.11 * t + 0.7 * k).cos() + 0.05 * (t % 7.0)
        });
        let y = Mat::from_fn(n, q, |i, m| {
            let t = (i + offset + 1) as f64;
            let base = match m {
                0 => 2.5 + 1.8 * x[(i, 0)] - 1.1 * x[(i, 1)] + 0.6 * x[(i, 2)],
                1 => -1.0 + 0.7 * x[(i, 1)] + 1.4 * x[(i, 3 % p)] - 0.5 * x[(i, 0)],
                _ => 0.8 - 0.9 * x[(i, 2 % p)] + 1.3 * x[(i, 4 % p)] + 0.4 * x[(i, 0)],
            };
            base + 0.15 * (0.37 * t + (m as f64)).sin()
        });
        (x, y)
    }

    #[test]
    fn pls_transform_y_multi_target_identities_and_dual_layout() -> SoResult<()> {
        let (x_train, y_train) = make_pls_dataset(40, 5, 3, 0);
        let (x_new, y_new) = make_pls_dataset(12, 5, 3, 100);

        for scale in [true, false] {
            let pls = PlsRegression::fit(x_train.as_ref(), y_train.as_ref(), 2, scale, 500, 1e-12)?;

            // 1. Independent Cholesky normal-equation projection oracle:
            //    R_y = Q (Q^T Q)^{-1}, U_new = Y_scaled * R_y (independent of fit's SVD pinv).
            let q = pls.y_loadings.as_ref();
            let qtq = mat_mul(q.transpose(), q)?;
            let qtq_inv = CholeskySolver::factor(qtq.as_ref())?.inverse()?;
            let r_y_ref = mat_mul(q, qtq_inv.as_ref())?;
            let y_new_scaled = Mat::from_fn(y_new.nrows(), 3, |i, j| {
                (y_new[(i, j)] - pls.y_mean[j]) / pls.y_std[j]
            });
            let u_ref = mat_mul(y_new_scaled.as_ref(), r_y_ref.as_ref())?;

            let u_cm = pls.transform_y(y_new.as_ref())?;
            assert_eq!(u_cm.shape(), (12, 2));
            for i in 0..12 {
                for k in 0..2 {
                    assert!(
                        (u_cm[(i, k)] - u_ref[(i, k)]).abs() < 1e-12,
                        "scale={scale} ({i},{k}): got={}, ref={}",
                        u_cm[(i, k)],
                        u_ref[(i, k)]
                    );
                }
            }

            // 2. Dual-layout parity: C-order (RowMajor) and F-order (ColMajor) match identically.
            let rm_buf = mat_to_row_major(y_new.as_ref());
            let y_new_ref = &y_new;
            let cm_buf: Vec<f64> = (0..3)
                .flat_map(|j| (0..12).map(move |i| y_new_ref[(i, j)]))
                .collect();
            let y_rm = mat_ref_row_major(&rm_buf, 12, 3)?;
            let y_cm = mat_ref_col_major(&cm_buf, 12, 3)?;
            let u_from_rm = pls.transform_y(y_rm)?;
            let u_from_cm = pls.transform_y(y_cm)?;
            for i in 0..12 {
                for k in 0..2 {
                    assert!((u_from_rm[(i, k)] - u_from_cm[(i, k)]).abs() < 1e-14);
                }
            }

            // 3. Cross-block projection identity: since Y_hat_scaled = T Q^T and Q^T R_y = I_K,
            //    transform_y(predict(X_new)) == transform(X_new) for full-column-rank Q (K <= q).
            let y_hat = pls.predict(x_new.as_ref())?;
            let u_from_pred = pls.transform_y(y_hat.as_ref())?;
            let t_new = pls.transform(x_new.as_ref())?;
            for i in 0..12 {
                for k in 0..2 {
                    assert!(
                        (u_from_pred[(i, k)] - t_new[(i, k)]).abs() < 1e-11,
                        "scale={scale} predict->transform_y mismatch ({i},{k}): {} vs {}",
                        u_from_pred[(i, k)],
                        t_new[(i, k)]
                    );
                }
            }

            // 4. Orthogonal projection residual and idempotence:
            //    (Y_scaled - U Q^T) Q == 0 and transform_y(U Q^T D_y + y_mean) == U.
            let y_proj_scaled = mat_mul_t(u_cm.as_ref(), q)?;
            let resid = Mat::from_fn(12, 3, |i, j| y_new_scaled[(i, j)] - y_proj_scaled[(i, j)]);
            let resid_q = mat_mul(resid.as_ref(), q)?;
            for i in 0..12 {
                for k in 0..2 {
                    assert!(
                        resid_q[(i, k)].abs() < 1e-12,
                        "residual not orthogonal to Q at ({i},{k}): {}",
                        resid_q[(i, k)]
                    );
                }
            }
            let y_proj = Mat::from_fn(12, 3, |i, j| {
                y_proj_scaled[(i, j)] * pls.y_std[j] + pls.y_mean[j]
            });
            let u_idem = pls.transform_y(y_proj.as_ref())?;
            for i in 0..12 {
                for k in 0..2 {
                    assert!((u_idem[(i, k)] - u_cm[(i, k)]).abs() < 1e-12);
                }
            }

            // 5. Training mean vector maps to exact zero scores.
            let mean_row = mat_ref_row_major(&pls.y_mean, 1, 3)?;
            let u_zero = pls.transform_y(mean_row)?;
            for k in 0..2 {
                assert!(u_zero[(0, k)].abs() < 1e-15);
            }
        }
        Ok(())
    }

    #[test]
    fn pls_transform_y_single_target_k1_k2_and_error_rejection() -> SoResult<()> {
        let (x_train, y_train) = make_pls_dataset(30, 4, 1, 10);
        let (_, y_new) = make_pls_dataset(8, 4, 1, 200);

        // 1. PLS1 with K = 1: exact scalar projection matches y_scores on training data
        //    and ((y - y_mean) / y_std) / q_0 on out-of-sample data across both layouts.
        for scale in [true, false] {
            let pls1 =
                PlsRegression::fit(x_train.as_ref(), y_train.as_ref(), 1, scale, 500, 1e-12)?;
            let u_train = pls1.transform_y(y_train.as_ref())?;
            for i in 0..30 {
                assert!((u_train[(i, 0)] - pls1.y_scores[(i, 0)]).abs() < 1e-12);
            }

            let y_rm_buf = mat_to_row_major(y_new.as_ref());
            let y_rm = mat_ref_row_major(&y_rm_buf, 8, 1)?;
            let u_cm = pls1.transform_y(y_new.as_ref())?;
            let u_rm = pls1.transform_y(y_rm)?;
            let q0 = pls1.y_loadings[(0, 0)];
            for i in 0..8 {
                let expected = ((y_new[(i, 0)] - pls1.y_mean[0]) / pls1.y_std[0]) / q0;
                assert!((u_cm[(i, 0)] - expected).abs() < 1e-12);
                assert!((u_rm[(i, 0)] - u_cm[(i, 0)]).abs() < 1e-14);
            }
        }

        // 2. PLS1 with K = 2 (K > q = 1): rank-1 Moore–Penrose identity R_y = Q / ||Q||_2^2.
        let pls1_k2 = PlsRegression::fit(x_train.as_ref(), y_train.as_ref(), 2, true, 500, 1e-12)?;
        let q0 = pls1_k2.y_loadings[(0, 0)];
        let q1 = pls1_k2.y_loadings[(0, 1)];
        let q_norm_sq = q0 * q0 + q1 * q1;
        let u_k2 = pls1_k2.transform_y(y_new.as_ref())?;
        assert_eq!(u_k2.shape(), (8, 2));
        for i in 0..8 {
            let y_sc = (y_new[(i, 0)] - pls1_k2.y_mean[0]) / pls1_k2.y_std[0];
            assert!((u_k2[(i, 0)] - y_sc * q0 / q_norm_sq).abs() < 1e-12);
            assert!((u_k2[(i, 1)] - y_sc * q1 / q_norm_sq).abs() < 1e-12);
        }

        // 3. Error rejection: dimension mismatch and NaN/Inf on both RowMajor and ColMajor inputs.
        let wrong_cols = Mat::<f64>::zeros(5, 2);
        assert!(matches!(
            pls1_k2.transform_y(wrong_cols.as_ref()),
            Err(SoError::DimensionMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));

        let (x2, y2) = make_pls_dataset(25, 4, 3, 5);
        let pls2 = PlsRegression::fit(x2.as_ref(), y2.as_ref(), 2, true, 500, 1e-12)?;
        assert!(matches!(
            pls2.transform_y(wrong_cols.as_ref()),
            Err(SoError::DimensionMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad_rm_data = [1.0, bad_val, 3.0, 4.0, 5.0, 6.0];
            let bad_rm = mat_ref_row_major(&bad_rm_data, 2, 3)?;
            assert!(matches!(
                pls2.transform_y(bad_rm),
                Err(SoError::NonFiniteInput { .. })
            ));

            let bad_cm_data = [1.0, 4.0, bad_val, 5.0, 3.0, 6.0];
            let bad_cm = mat_ref_col_major(&bad_cm_data, 2, 3)?;
            assert!(matches!(
                pls2.transform_y(bad_cm),
                Err(SoError::NonFiniteInput { .. })
            ));
        }
        Ok(())
    }
}
