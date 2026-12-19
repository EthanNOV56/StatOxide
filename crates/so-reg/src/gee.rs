//! Generalized Estimating Equations (GEE; Liang & Zeger 1986) for clustered and longitudinal
//! marginal models with Independence, Exchangeable, AR(1), and Unstructured working correlation
//! structures, Liang–Zeger cluster sandwich standard errors, and Pan (2001) QIC/QICu selection.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable, validate_positive};
use so_linalg::{
    CholeskySolver, Mat, MatRef, SymEigSolver, col_ref_from_slice, col_to_vec, mat_mul, mat_mul_t,
    mat_vec_mul, validate_finite_mat,
};

use crate::glm::{GlmConfig, GlmFamily, GlmLink, GlmModel};
use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, normal_inference,
    resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, validate_xy,
};

/// Working correlation structure for within-cluster observations in [`GeeModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkingCorrelation {
    /// Zero within-cluster correlation ($R_g = I_{m_g}$).
    Independence,
    /// Equicorrelated / compound symmetry ($R_{ts} = \alpha$ for $t \ne s$).
    #[default]
    Exchangeable,
    /// First-order autoregressive ($R_{ts} = \alpha^{|t - s|}$).
    Ar1,
    /// Free symmetric unstructured correlation matrix ($R_{ts}$ estimated per lag pair).
    Unstructured,
}

/// Configuration for [`GeeModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeeConfig {
    /// GLM marginal mean-variance family.
    pub family: GlmFamily,
    /// Optional link function (`None` uses the family's canonical/default link).
    pub link: Option<GlmLink>,
    /// Within-cluster working correlation structure.
    pub correlation: WorkingCorrelation,
    /// Maximum alternating Fisher-scoring iterations (default `100`).
    pub max_iter: usize,
    /// Parameter convergence tolerance $\|\Delta \beta\|_\infty \le \text{tol}$ (default `1e-8`).
    pub tol: f64,
    /// Significance level for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl GeeConfig {
    /// Create a default GEE configuration for `family` and `correlation`.
    #[must_use]
    pub fn new(family: GlmFamily, correlation: WorkingCorrelation) -> Self {
        Self {
            family,
            link: None,
            correlation,
            max_iter: 100,
            tol: 1e-8,
            alpha: 0.05,
        }
    }

    /// Override the link function.
    #[must_use]
    pub fn with_link(mut self, link: GlmLink) -> Self {
        self.link = Some(link);
        self
    }
}

/// Fitted Generalized Estimating Equations (GEE) result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeeFit {
    /// Marginal GLM family.
    pub family: GlmFamily,
    /// Link function.
    pub link: GlmLink,
    /// Working correlation structure.
    pub correlation: WorkingCorrelation,
    /// Estimated marginal regression coefficients $\hat{\beta}$.
    pub coefficients: Vec<f64>,
    /// Liang–Zeger robust cluster sandwich covariance matrix $\hat{V}_{\text{rob}}$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// Model-based (naive) inverse Fisher covariance matrix $\hat{V}_{\text{naive}}$.
    #[serde(with = "serde_mat")]
    pub vcov_naive: Mat<f64>,
    /// Robust Liang–Zeger standard errors.
    pub std_errors: Vec<f64>,
    /// Model-based (naive) standard errors.
    pub naive_std_errors: Vec<f64>,
    /// Robust asymptotic $z$-statistics.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values from robust $z$-statistics.
    pub p_values: Vec<f64>,
    /// Robust `(1 - alpha)` confidence intervals.
    pub conf_int: Vec<ConfInt>,
    /// Fitted marginal means $\hat{\mu} = g^{-1}(X \hat{\beta})$.
    pub mu: Vec<f64>,
    /// Estimated dispersion scale $\hat{\phi}$.
    pub scale: f64,
    /// Estimated scalar working correlation parameter $\hat{\alpha}$ (`0.0` for `Independence`;
    /// average off-diagonal correlation for `Unstructured`).
    pub corr_param: f64,
    /// Estimated working correlation matrix of dimension `max_cluster_size x max_cluster_size`.
    #[serde(with = "serde_mat")]
    pub working_corr: Mat<f64>,
    /// Pan (2001) Quasi-likelihood under the Independence model Criterion (QIC).
    pub qic: f64,
    /// Pan (2001) simplified QICu $= -2 Q + 2 p$.
    pub qic_u: f64,
    /// Number of observations $N$.
    pub n_obs: usize,
    /// Number of clusters $G$.
    pub n_clusters: usize,
    /// Number of GEE scoring iterations executed.
    pub iterations: usize,
    /// Whether parameter step converged within tolerance.
    pub converged: bool,
    /// Predictor column names.
    pub col_names: Vec<String>,
}

impl GeeFit {
    /// Predict expected marginal responses $\hat{\mu}_{\text{new}} = g^{-1}(X_{\text{new}} \hat{\beta})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn predict_mean(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "GeeFit::predict_mean columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let eta = mat_vec_mul(x_new, &self.coefficients)?;
        Ok(eta.into_iter().map(|e| self.link.inv_link(e)).collect())
    }

    /// Construct a formatted [`SummaryTable`] of GEE results.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Family".to_owned(), format!("{:?}", self.family)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            ("Working Corr".to_owned(), format!("{:?}", self.correlation)),
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Clusters".to_owned(), format!("{}", self.n_clusters)),
            ("Scale (phi)".to_owned(), format!("{:.4}", self.scale)),
            ("Corr Param".to_owned(), format!("{:.4}", self.corr_param)),
            ("QIC".to_owned(), format!("{:.4}", self.qic)),
            ("QICu".to_owned(), format!("{:.4}", self.qic_u)),
            ("Iterations".to_owned(), format!("{}", self.iterations)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        build_summary_table(
            "Generalized Estimating Equations (GEE) Results",
            metadata,
            &coefs,
            vec!["Standard errors: Liang-Zeger robust cluster sandwich".to_owned()],
        )
    }
}

/// Build an SPD correlation matrix of dimension `m x m` for the active working structure.
fn build_working_corr_matrix(
    correlation: WorkingCorrelation,
    pearson_by_group: &[Vec<f64>],
    phi: f64,
    p: usize,
    max_m: usize,
) -> SoResult<(Mat<f64>, f64)> {
    if max_m <= 1 {
        return Ok((Mat::<f64>::identity(max_m.max(1), max_m.max(1)), 0.0));
    }
    let phi_safe = phi.max(1e-12);
    Ok(match correlation {
        WorkingCorrelation::Independence => (Mat::<f64>::identity(max_m, max_m), 0.0),
        WorkingCorrelation::Exchangeable => {
            let mut sum_prod = 0.0_f64;
            let mut n_pairs = 0usize;
            for r in pearson_by_group {
                let m = r.len();
                for t in 0..m {
                    for s in (t + 1)..m {
                        sum_prod += r[t] * r[s];
                        n_pairs += 1;
                    }
                }
            }
            let denom = ((n_pairs as f64) - (p as f64)).max(1.0) * phi_safe;
            let lo = -1.0 / ((max_m - 1) as f64) + 1e-3;
            let alpha = if n_pairs > 0 {
                (sum_prod / denom).clamp(lo, 0.995)
            } else {
                0.0
            };
            let mat = Mat::from_fn(max_m, max_m, |i, j| if i == j { 1.0 } else { alpha });
            (mat, alpha)
        }
        WorkingCorrelation::Ar1 => {
            let mut sum_prod = 0.0_f64;
            let mut n_pairs = 0usize;
            for r in pearson_by_group {
                for w in r.windows(2) {
                    sum_prod += w[0] * w[1];
                    n_pairs += 1;
                }
            }
            let denom = ((n_pairs as f64) - (p as f64)).max(1.0) * phi_safe;
            let alpha = if n_pairs > 0 {
                (sum_prod / denom).clamp(-0.99, 0.99)
            } else {
                0.0
            };
            let mat = Mat::from_fn(max_m, max_m, |i, j| {
                let lag = i.abs_diff(j) as i32;
                alpha.powi(lag)
            });
            (mat, alpha)
        }
        WorkingCorrelation::Unstructured => {
            let mut sums = Mat::<f64>::zeros(max_m, max_m);
            let mut counts = vec![vec![0usize; max_m]; max_m];
            for r in pearson_by_group {
                let m = r.len();
                for t in 0..m {
                    for s in (t + 1)..m {
                        sums[(t, s)] += r[t] * r[s];
                        counts[t][s] += 1;
                    }
                }
            }
            let mut r_mat = Mat::<f64>::identity(max_m, max_m);
            let mut off_sum = 0.0_f64;
            let mut off_cnt = 0usize;
            for t in 0..max_m {
                for s in (t + 1)..max_m {
                    let c = counts[t][s];
                    let val = if c > 0 {
                        let denom = ((c as f64) - (p as f64)).max(1.0) * phi_safe;
                        (sums[(t, s)] / denom).clamp(-0.98, 0.98)
                    } else {
                        0.0
                    };
                    r_mat[(t, s)] = val;
                    r_mat[(s, t)] = val;
                    off_sum += val;
                    off_cnt += 1;
                }
            }
            // Project onto strictly PD correlation cone if needed.
            if CholeskySolver::factor(r_mat.as_ref()).is_err()
                && let Ok(eig) = SymEigSolver::factor(r_mat.as_ref())
            {
                let psd = eig.nearest_psd(1e-4)?;
                let diag_inv: Vec<f64> = (0..max_m)
                    .map(|i| 1.0 / psd[(i, i)].max(1e-8).sqrt())
                    .collect();
                for i in 0..max_m {
                    for j in 0..max_m {
                        r_mat[(i, j)] = if i == j {
                            1.0
                        } else {
                            (psd[(i, j)] * diag_inv[i] * diag_inv[j]).clamp(-0.99, 0.99)
                        };
                    }
                }
            }
            let avg = if off_cnt > 0 {
                off_sum / (off_cnt as f64)
            } else {
                0.0
            };
            (r_mat, avg)
        }
    })
}

/// Factor $V_g$ with tiny relative diagonal fallback if a cluster correlation block is ill-conditioned.
fn factor_cluster_cov(v_g: MatRef<'_, f64>) -> SoResult<CholeskySolver> {
    if let Ok(chol) = CholeskySolver::factor(v_g) {
        return Ok(chol);
    }
    let m = v_g.nrows();
    let mut work = v_g.to_owned_mat();
    for &shift in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-2] {
        for i in 0..m {
            let d = v_g[(i, i)].abs().max(1.0);
            work[(i, i)] = v_g[(i, i)] + shift * d;
        }
        if let Ok(chol) = CholeskySolver::factor(work.as_ref()) {
            return Ok(chol);
        }
    }
    CholeskySolver::factor(v_g)
}

/// Generalized Estimating Equations (Liang & Zeger 1986) estimator.
#[derive(Debug, Clone, Copy, Default)]
pub struct GeeModel;

impl GeeModel {
    /// Fit a GEE model on clustered/longitudinal data grouped by `groups`.
    ///
    /// Observations within the same cluster retain their relative input order (used by `Ar1`
    /// and `Unstructured` correlation structures).
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if inputs, family/link, group lengths, or tolerances are invalid,
    /// or fewer than 2 clusters are present.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        groups: &[usize],
        config: &GeeConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<GeeFit> {
        let (n, p) = validate_xy("GeeModel::fit", x, y)?;
        if crate::utils::factor_equilibrated_qr_mat(x, n)?.0.rank() < p {
            return Err(SoError::SingularMatrix(
                "GeeModel::fit: design matrix is rank-deficient".to_owned(),
            ));
        }
        if groups.len() != n {
            return Err(SoError::DimensionMismatch {
                context: "GeeModel::fit groups".to_owned(),
                expected: n,
                actual: groups.len(),
            });
        }
        if config.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "GeeConfig::max_iter must be at least 1".to_owned(),
            ));
        }
        validate_positive("GeeConfig::tol", config.tol)?;
        config.family.validate()?;
        config.family.validate_response(y)?;
        let link = config.link.unwrap_or_else(|| config.family.default_link());
        link.validate()?;
        let names = resolve_col_names(p, col_names)?;

        // Partition rows deterministically by cluster id, preserving within-cluster time ordering.
        let mut cluster_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &gid) in groups.iter().enumerate() {
            cluster_map.entry(gid).or_default().push(i);
        }
        let clusters: Vec<Vec<usize>> = cluster_map.into_values().collect();
        let n_clusters = clusters.len();
        if n_clusters < 2 {
            return Err(SoError::InsufficientObservations {
                context: "GeeModel::fit requires at least 2 clusters".to_owned(),
                required: 2,
                actual: n_clusters,
            });
        }
        let max_m = clusters.iter().map(Vec::len).max().unwrap_or(1);

        // Initialize beta from independence GLM.
        let glm_init = GlmModel::fit(x, y, &GlmConfig::new(config.family).with_link(link), None)?;
        let mut beta = glm_init.coefficients;
        let mut working_corr = Mat::<f64>::identity(max_m, max_m);
        let mut corr_param = 0.0_f64;

        let mut converged = false;
        let mut iterations = 0usize;

        for iter in 0..config.max_iter {
            iterations = iter + 1;

            let eta = mat_vec_mul(x, &beta)?;
            let mu: Vec<f64> = eta.iter().map(|&e| link.inv_link(e)).collect();

            // Compute Pearson residuals & scale phi.
            let mut pearson_sq_sum = 0.0_f64;
            let mut pearson_by_group = Vec::with_capacity(n_clusters);
            for rows in &clusters {
                let mut r_g = Vec::with_capacity(rows.len());
                for &idx in rows {
                    let var = config.family.variance(mu[idx]).max(1e-15);
                    let r = (y[idx] - mu[idx]) / var.sqrt();
                    pearson_sq_sum += r * r;
                    r_g.push(r);
                }
                pearson_by_group.push(r_g);
            }
            let df_resid = ((n as f64) - (p as f64)).max(1.0);
            let scale = if config.family.has_unit_dispersion() {
                1.0
            } else {
                (pearson_sq_sum / df_resid).max(1e-12)
            };

            let (r_full, alpha_hat) =
                build_working_corr_matrix(config.correlation, &pearson_by_group, scale, p, max_m)?;
            working_corr = r_full;
            corr_param = alpha_hat;

            // Assemble GEE Fisher scoring information I_0 = sum D_g^T V_g^{-1} D_g and score U.
            let mut info_mat = Mat::<f64>::zeros(p, p);
            let mut score = vec![0.0_f64; p];

            for rows in &clusters {
                let m = rows.len();
                let mut d_g = Mat::<f64>::zeros(m, p);
                let mut sqrt_v = Vec::with_capacity(m);
                let mut resid_g = Vec::with_capacity(m);
                for (r_i, &idx) in rows.iter().enumerate() {
                    let dmu = link.dmu_deta(eta[idx]);
                    for j in 0..p {
                        d_g[(r_i, j)] = dmu * x[(idx, j)];
                    }
                    sqrt_v.push(config.family.variance(mu[idx]).max(1e-15).sqrt());
                    resid_g.push(y[idx] - mu[idx]);
                }

                let mut v_g = Mat::from_fn(m, m, |a, b| {
                    scale * sqrt_v[a] * working_corr[(a, b)] * sqrt_v[b]
                });
                symmetrize(&mut v_g);
                let chol_v = factor_cluster_cov(v_g.as_ref())?;

                let vinv_d = chol_v.solve_mat(d_g.as_ref())?;
                let vinv_e = col_to_vec(chol_v.solve(col_ref_from_slice(&resid_g))?.as_ref());

                let h_g = mat_mul(d_g.as_ref().transpose(), vinv_d.as_ref())?;
                let u_g = mat_vec_mul(d_g.as_ref().transpose(), &vinv_e)?;

                for j in 0..p {
                    score[j] += u_g[j];
                    for i in 0..p {
                        info_mat[(i, j)] += h_g[(i, j)];
                    }
                }
            }
            symmetrize(&mut info_mat);

            let inv_info = invert_symmetric_matrix(info_mat.as_ref())?;
            let step = mat_vec_mul(inv_info.as_ref(), &score)?;
            let step_inf = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let damp = if step_inf > 5.0 { 5.0 / step_inf } else { 1.0 };

            let mut max_delta = 0.0_f64;
            for (b, &ds) in beta.iter_mut().zip(step.iter()) {
                let adj = damp * ds;
                *b += adj;
                max_delta = max_delta.max(adj.abs());
            }

            let beta_scale = beta.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
            if max_delta <= config.tol * beta_scale {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "GEE".to_owned(),
                iterations,
                detail: format!(
                    "GEE failed to converge within {} iterations",
                    config.max_iter
                ),
            });
        }

        // Evaluate final fitted quantities, Liang-Zeger sandwich covariance, and Pan (2001) QIC.
        let eta_final = mat_vec_mul(x, &beta)?;
        let mu_final: Vec<f64> = eta_final.iter().map(|&e| link.inv_link(e)).collect();

        // Recompute info and meat at converged beta for exact terminal SEs.
        let mut info_mat = Mat::<f64>::zeros(p, p);
        let mut meat_mat = Mat::<f64>::zeros(p, p);
        let mut pearson_sq_sum = 0.0_f64;
        for (i, &yi) in y.iter().enumerate() {
            let var = config.family.variance(mu_final[i]).max(1e-15);
            let r = (yi - mu_final[i]) / var.sqrt();
            pearson_sq_sum += r * r;
        }
        let df_resid = ((n as f64) - (p as f64)).max(1.0);
        let scale = if config.family.has_unit_dispersion() {
            1.0
        } else {
            (pearson_sq_sum / df_resid).max(1e-12)
        };

        for rows in &clusters {
            let m = rows.len();
            let mut d_g = Mat::<f64>::zeros(m, p);
            let mut sqrt_v = Vec::with_capacity(m);
            let mut resid_g = Vec::with_capacity(m);
            for (r_i, &idx) in rows.iter().enumerate() {
                let dmu = link.dmu_deta(eta_final[idx]);
                for j in 0..p {
                    d_g[(r_i, j)] = dmu * x[(idx, j)];
                }
                sqrt_v.push(config.family.variance(mu_final[idx]).max(1e-15).sqrt());
                resid_g.push(y[idx] - mu_final[idx]);
            }
            let mut v_g = Mat::from_fn(m, m, |a, b| {
                scale * sqrt_v[a] * working_corr[(a, b)] * sqrt_v[b]
            });
            symmetrize(&mut v_g);
            let chol_v = factor_cluster_cov(v_g.as_ref())?;
            let vinv_d = chol_v.solve_mat(d_g.as_ref())?;
            let vinv_e = col_to_vec(chol_v.solve(col_ref_from_slice(&resid_g))?.as_ref());
            let h_g = mat_mul(d_g.as_ref().transpose(), vinv_d.as_ref())?;
            let u_g = mat_vec_mul(d_g.as_ref().transpose(), &vinv_e)?;
            for j in 0..p {
                for i in 0..p {
                    info_mat[(i, j)] += h_g[(i, j)];
                    meat_mat[(i, j)] += u_g[i] * u_g[j];
                }
            }
        }
        symmetrize(&mut info_mat);
        symmetrize(&mut meat_mat);

        let vcov_naive = invert_symmetric_matrix(info_mat.as_ref())?;
        let tmp = mat_mul(vcov_naive.as_ref(), meat_mat.as_ref())?;
        let mut vcov = mat_mul_t(tmp.as_ref(), vcov_naive.as_ref())?;
        symmetrize(&mut vcov);

        let std_errors = std_errors_from_vcov(vcov.as_ref());
        let naive_std_errors = std_errors_from_vcov(vcov_naive.as_ref());
        let (z_values, p_values, conf_int) = normal_inference(&beta, &std_errors, config.alpha)?;

        // Pan (2001) QIC & QICu: QIC = -2 Q(beta_hat) + 2 tr(Omega_I * V_rob).
        let q_val = config.family.quasi_log_likelihood(y, &mu_final);
        let mut omega_i = Mat::<f64>::zeros(p, p);
        for i in 0..n {
            let dmu = link.dmu_deta(eta_final[i]);
            let var = config.family.variance(mu_final[i]).max(1e-15);
            let wi = (dmu * dmu) / (scale * var);
            for c in 0..p {
                let w_xc = wi * x[(i, c)];
                for r in c..p {
                    let add = w_xc * x[(i, r)];
                    omega_i[(r, c)] += add;
                    if r != c {
                        omega_i[(c, r)] += add;
                    }
                }
            }
        }
        let mut trace_penalty = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                trace_penalty += omega_i[(i, j)] * vcov[(j, i)];
            }
        }
        let qic = -2.0 * q_val + 2.0 * trace_penalty;
        let qic_u = -2.0 * q_val + 2.0 * (p as f64);

        Ok(GeeFit {
            family: config.family,
            link,
            correlation: config.correlation,
            coefficients: beta,
            vcov,
            vcov_naive,
            std_errors,
            naive_std_errors,
            z_values,
            p_values,
            conf_int,
            mu: mu_final,
            scale,
            corr_param,
            working_corr,
            qic,
            qic_u,
            n_obs: n,
            n_clusters,
            iterations,
            converged,
            col_names: names,
        })
    }
}
