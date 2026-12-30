//! Structured random-effects covariance parameterizations $\theta \mapsto \Lambda_\theta$
//! ($\Sigma_\theta = \Lambda_\theta \Lambda_\theta^\top$) and exact analytic Jacobians
//! $\partial \Lambda_\theta / \partial \theta_k$ for [`crate::mixed::LmmModel`] and
//! [`crate::mixed::GlmmModel`].

use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, validate_finite_slice};
use so_linalg::{Mat, MatRef, mat_mul_t};
use so_special::expit;

use crate::utils::symmetrize;

/// Random-effects covariance structure (`glmmTMB` / `MixedModels.jl` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "structure", rename_all = "snake_case")]
pub enum RandomCovStructure {
    /// Unconstrained positive-definite covariance via lower-triangular log-Cholesky ($d_\theta = q(q+1)/2$).
    #[default]
    Unstructured,
    /// Independent random effects with distinct log-SDs ($d_\theta = q$).
    Diagonal,
    /// Compound symmetry (exchangeable correlation $\rho \in (-1/(q-1), 1)$) with either
    /// homogeneous (`false`, $d_\theta = 2$) or heterogeneous (`true`, $d_\theta = q + 1$) SDs.
    CompoundSymmetry {
        /// Whether random-effect standard deviations vary across coordinates (`false` = common $\sigma$).
        heterogeneous: bool,
    },
    /// Stationary first-order autoregressive $\operatorname{AR}(1)$ correlation $\rho^{|i-j|}$ ($d_\theta = 2$).
    Ar1,
    /// Continuous-time Ornstein–Uhlenbeck correlation $\exp(-\alpha |t_i - t_j|)$ on irregular
    /// coordinates $t_0 < t_1 < \dots < t_{q-1}$ ($d_\theta = 2$).
    OrnsteinUhlenbeck,
    /// Stationary symmetric Toeplitz covariance via PACF / Durbin–Levinson parameterization ($d_\theta = q$).
    Toeplitz,
    /// Reduced-rank factor covariance $\Sigma = \Lambda \Lambda^\top$ with lower-trapezoidal
    /// $\Lambda \in \mathbb{R}^{q \times d}$ ($1 \le d \le q$, $d_\theta = q d - d(d-1)/2$).
    ReducedRank {
        /// Latent factor rank $1 \le d \le q$.
        rank: usize,
    },
}

impl RandomCovStructure {
    /// Validate that this covariance structure is compatible with random-effect dimension `q`
    /// and optional time coordinates `time_coords` (required to be strictly increasing for `OrnsteinUhlenbeck`
    /// if provided; defaults to `0, 1, ..., q - 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::DimensionMismatch`] on invalid dimensions.
    pub fn validate(&self, q: usize, time_coords: Option<&[f64]>) -> SoResult<()> {
        if q == 0 {
            return Err(SoError::InvalidInput(
                "RandomCovStructure requires random-effect dimension q >= 1".to_owned(),
            ));
        }
        if let Self::ReducedRank { rank } = *self
            && (rank == 0 || rank > q)
        {
            return Err(SoError::InvalidInput(format!(
                "RandomCovStructure::ReducedRank requires 1 <= rank <= q ({q}), got rank={rank}"
            )));
        }
        if let Some(tc) = time_coords {
            if tc.len() != q {
                return Err(SoError::DimensionMismatch {
                    context: "RandomCovStructure time_coords".to_owned(),
                    expected: q,
                    actual: tc.len(),
                });
            }
            validate_finite_slice("time_coords", tc)?;
            for w in tc.windows(2) {
                if w[1] <= w[0] {
                    return Err(SoError::InvalidInput(format!(
                        "OrnsteinUhlenbeck time_coords must be strictly increasing, got {} then {}",
                        w[0], w[1]
                    )));
                }
            }
        }
        Ok(())
    }

    /// Number of whitened latent columns $d$ in $\Lambda_\theta \in \mathbb{R}^{q \times d}$.
    #[must_use]
    pub const fn factor_cols(&self, q: usize) -> usize {
        match *self {
            Self::ReducedRank { rank } => rank,
            _ => q,
        }
    }

    /// Number of unconstrained covariance parameters $d_\theta$ for random-effect dimension `q`.
    #[must_use]
    pub const fn n_params(&self, q: usize) -> usize {
        match *self {
            Self::Unstructured => q * (q + 1) / 2,
            Self::Diagonal => q,
            Self::CompoundSymmetry { heterogeneous } => {
                if q <= 1 {
                    1
                } else if heterogeneous {
                    q + 1
                } else {
                    2
                }
            }
            Self::Ar1 | Self::OrnsteinUhlenbeck => {
                if q <= 1 {
                    1
                } else {
                    2
                }
            }
            Self::Toeplitz => q,
            Self::ReducedRank { rank } => q * rank - rank * (rank - 1) / 2,
        }
    }

    /// Default initial unconstrained parameter vector $\theta_0 \in \mathbb{R}^{d_\theta}$
    /// corresponding to a well-conditioned diagonal covariance with SD $\approx e^{-0.5} \approx 0.606$.
    #[must_use]
    pub fn default_init_theta(&self, q: usize) -> Vec<f64> {
        let log_sd0 = -0.5_f64;
        match *self {
            Self::Unstructured => {
                let mut t = vec![0.0_f64; self.n_params(q)];
                let mut idx = 0usize;
                for i in 0..q {
                    for j in 0..=i {
                        if i == j {
                            t[idx] = log_sd0;
                        }
                        idx += 1;
                    }
                }
                t
            }
            Self::Diagonal => vec![log_sd0; q],
            Self::CompoundSymmetry { heterogeneous } => {
                if q <= 1 {
                    vec![log_sd0]
                } else if heterogeneous {
                    let mut t = vec![log_sd0; q + 1];
                    // psi corresponding to rho = 0: expit(psi) = 1 / q => psi = -ln(q - 1).
                    t[q] = -((q - 1) as f64).ln();
                    t
                } else {
                    vec![log_sd0, -((q - 1) as f64).ln()]
                }
            }
            Self::Ar1 => {
                if q <= 1 {
                    vec![log_sd0]
                } else {
                    vec![log_sd0, 0.2]
                }
            }
            Self::OrnsteinUhlenbeck => {
                if q <= 1 {
                    vec![log_sd0]
                } else {
                    vec![log_sd0, -0.3]
                }
            }
            Self::Toeplitz => {
                let mut t = vec![0.0_f64; q];
                if q > 0 {
                    t[0] = log_sd0;
                }
                t
            }
            Self::ReducedRank { rank } => {
                let mut t = vec![0.0_f64; self.n_params(q)];
                let mut idx = 0usize;
                for j in 0..rank {
                    t[idx] = log_sd0;
                    idx += 1;
                    for _i in (j + 1)..q {
                        t[idx] = 0.0;
                        idx += 1;
                    }
                }
                t
            }
        }
    }

    /// Recommended finite box bounds `(lo, hi)` for each parameter in $\theta \in \mathbb{R}^{d_\theta}$.
    #[must_use]
    pub fn default_bounds(&self, q: usize) -> Vec<(Option<f64>, Option<f64>)> {
        match *self {
            Self::Unstructured => {
                let mut b = Vec::with_capacity(self.n_params(q));
                for i in 0..q {
                    for j in 0..=i {
                        if i == j {
                            b.push((Some(-10.0), Some(6.0)));
                        } else {
                            b.push((Some(-50.0), Some(50.0)));
                        }
                    }
                }
                b
            }
            Self::Diagonal => vec![(Some(-10.0), Some(6.0)); q],
            Self::CompoundSymmetry { heterogeneous } => {
                if q <= 1 {
                    vec![(Some(-10.0), Some(6.0))]
                } else if heterogeneous {
                    let mut b = vec![(Some(-10.0), Some(6.0)); q];
                    b.push((Some(-12.0), Some(12.0)));
                    b
                } else {
                    vec![(Some(-10.0), Some(6.0)), (Some(-12.0), Some(12.0))]
                }
            }
            Self::Ar1 => {
                if q <= 1 {
                    vec![(Some(-10.0), Some(6.0))]
                } else {
                    vec![(Some(-10.0), Some(6.0)), (Some(-6.0), Some(6.0))]
                }
            }
            Self::OrnsteinUhlenbeck => {
                if q <= 1 {
                    vec![(Some(-10.0), Some(6.0))]
                } else {
                    vec![(Some(-10.0), Some(6.0)), (Some(-8.0), Some(8.0))]
                }
            }
            Self::Toeplitz => {
                let mut b = Vec::with_capacity(q);
                if q > 0 {
                    b.push((Some(-10.0), Some(6.0)));
                    for _ in 1..q {
                        b.push((Some(-6.0), Some(6.0)));
                    }
                }
                b
            }
            Self::ReducedRank { rank } => {
                let mut b = Vec::with_capacity(self.n_params(q));
                for j in 0..rank {
                    b.push((Some(-10.0), Some(6.0)));
                    for _i in (j + 1)..q {
                        b.push((Some(-50.0), Some(50.0)));
                    }
                }
                b
            }
        }
    }

    /// Build the Cholesky / loading factor $\Lambda_\theta \in \mathbb{R}^{q \times d}$ from
    /// unconstrained parameters `theta`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] if `theta.len()` mismatches `self.n_params(q)` or parameters are non-finite.
    pub fn build_lambda(
        &self,
        q: usize,
        theta: &[f64],
        time_coords: Option<&[f64]>,
    ) -> SoResult<Mat<f64>> {
        self.validate(q, time_coords)?;
        let expected = self.n_params(q);
        if theta.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: format!("RandomCovStructure::{self:?} theta"),
                expected,
                actual: theta.len(),
            });
        }
        validate_finite_slice("theta", theta)?;
        let (lam, _) = eval_lambda_and_derivs(*self, q, theta, time_coords, false)?;
        Ok(lam)
    }

    /// Build $\Lambda_\theta \in \mathbb{R}^{q \times d}$ AND contract gradient matrix
    /// $G_\Lambda = \partial \mathcal{J} / \partial \Lambda_\theta \in \mathbb{R}^{q \times d}$
    /// into $\nabla_\theta \mathcal{J} \in \mathbb{R}^{d_\theta}$ via
    /// $(\nabla_\theta \mathcal{J})_k = \operatorname{tr}(G_\Lambda^\top \partial \Lambda_\theta / \partial \theta_k)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or non-finite inputs.
    pub fn contract_grad(
        &self,
        q: usize,
        theta: &[f64],
        time_coords: Option<&[f64]>,
        g_lambda: MatRef<'_, f64>,
    ) -> SoResult<Vec<f64>> {
        self.validate(q, time_coords)?;
        let d = self.factor_cols(q);
        if g_lambda.nrows() != q || g_lambda.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: "RandomCovStructure::contract_grad g_lambda".to_owned(),
                expected: q * d,
                actual: g_lambda.nrows() * g_lambda.ncols(),
            });
        }
        let (_, d_lams) = eval_lambda_and_derivs(*self, q, theta, time_coords, true)?;
        let mut grad = Vec::with_capacity(d_lams.len());
        for d_lam in &d_lams {
            let mut acc = 0.0_f64;
            for j in 0..d {
                for i in 0..q {
                    acc += g_lambda[(i, j)] * d_lam[(i, j)];
                }
            }
            grad.push(acc);
        }
        Ok(grad)
    }

    /// Build $\Lambda_\theta$ and all analytic derivative matrices
    /// $\{\partial \Lambda_\theta / \partial \theta_k\}_{k=0}^{d_\theta - 1}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid dimensions or non-finite parameters.
    pub fn build_lambda_and_jacobian(
        &self,
        q: usize,
        theta: &[f64],
        time_coords: Option<&[f64]>,
    ) -> SoResult<(Mat<f64>, Vec<Mat<f64>>)> {
        self.validate(q, time_coords)?;
        let expected = self.n_params(q);
        if theta.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: format!("RandomCovStructure::{self:?} theta"),
                expected,
                actual: theta.len(),
            });
        }
        validate_finite_slice("theta", theta)?;
        eval_lambda_and_derivs(*self, q, theta, time_coords, true)
    }

    /// Compute the symmetric covariance matrix $\Sigma_\theta = \Lambda_\theta \Lambda_\theta^\top \in \mathbb{R}^{q \times q}$.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::build_lambda`].
    pub fn build_cov(
        &self,
        q: usize,
        theta: &[f64],
        time_coords: Option<&[f64]>,
    ) -> SoResult<Mat<f64>> {
        let lam = self.build_lambda(q, theta, time_coords)?;
        let mut cov = mat_mul_t(lam.as_ref(), lam.as_ref())?;
        symmetrize(&mut cov)?;
        Ok(cov)
    }

    /// $O(q)$ matrix-free forward apply $b = \Lambda_\theta u$ for Markov structures (`Ar1`, `OrnsteinUhlenbeck`),
    /// falling back to direct triangular/dense multiply for general structures.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on dimension mismatch or invalid parameters.
    pub fn apply_lambda_vec(
        &self,
        q: usize,
        theta: &[f64],
        time_coords: Option<&[f64]>,
        u: &[f64],
    ) -> SoResult<Vec<f64>> {
        let d = self.factor_cols(q);
        if u.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "apply_lambda_vec u".to_owned(),
                expected: d,
                actual: u.len(),
            });
        }
        match *self {
            Self::Ar1 if q >= 2 => {
                let sigma = theta[0].exp();
                let psi = theta[1];
                let rho = psi.tanh();
                let s = 1.0 / psi.cosh();
                let mut b = vec![0.0_f64; q];
                b[0] = sigma * u[0];
                for i in 1..q {
                    b[i] = rho * b[i - 1] + sigma * s * u[i];
                }
                Ok(b)
            }
            Self::OrnsteinUhlenbeck if q >= 2 => {
                let sigma = theta[0].exp();
                let alpha = theta[1].exp();
                let default_t: Vec<f64> = (0..q).map(|i| i as f64).collect();
                let ts = time_coords.unwrap_or(&default_t);
                let mut b = vec![0.0_f64; q];
                b[0] = sigma * u[0];
                for k in 1..q {
                    let dt = ts[k] - ts[k - 1];
                    let rho_k = (-alpha * dt).exp();
                    let s_k = (-(-2.0 * alpha * dt).exp_m1()).max(0.0).sqrt();
                    b[k] = rho_k * b[k - 1] + sigma * s_k * u[k];
                }
                Ok(b)
            }
            _ => {
                let lam = self.build_lambda(q, theta, time_coords)?;
                so_linalg::mat_vec_mul(lam.as_ref(), u)
            }
        }
    }
}

/// Core exact parameterization evaluator for all 7 [`RandomCovStructure`] variants (`#131 §5` + `#133 #5`).
fn eval_lambda_and_derivs(
    structure: RandomCovStructure,
    q: usize,
    theta: &[f64],
    time_coords: Option<&[f64]>,
    need_derivs: bool,
) -> SoResult<(Mat<f64>, Vec<Mat<f64>>)> {
    match structure {
        RandomCovStructure::Unstructured => {
            let mut lam = Mat::zeros(q, q);
            let mut derivs = if need_derivs {
                Vec::with_capacity(theta.len())
            } else {
                Vec::new()
            };
            let mut idx = 0usize;
            for i in 0..q {
                for j in 0..=i {
                    let val = if i == j { theta[idx].exp() } else { theta[idx] };
                    lam[(i, j)] = val;
                    if need_derivs {
                        let mut d_mat = Mat::zeros(q, q);
                        d_mat[(i, j)] = if i == j { val } else { 1.0 };
                        derivs.push(d_mat);
                    }
                    idx += 1;
                }
            }
            Ok((lam, derivs))
        }
        RandomCovStructure::Diagonal => {
            let mut lam = Mat::zeros(q, q);
            let mut derivs = if need_derivs {
                Vec::with_capacity(q)
            } else {
                Vec::new()
            };
            for (k, &tk) in theta.iter().enumerate() {
                let ek = tk.exp();
                lam[(k, k)] = ek;
                if need_derivs {
                    let mut d_mat = Mat::zeros(q, q);
                    d_mat[(k, k)] = ek;
                    derivs.push(d_mat);
                }
            }
            Ok((lam, derivs))
        }
        RandomCovStructure::CompoundSymmetry { heterogeneous } => {
            if q == 1 {
                let s0 = theta[0].exp();
                let mut lam = Mat::zeros(1, 1);
                lam[(0, 0)] = s0;
                let derivs = if need_derivs {
                    vec![lam.clone()]
                } else {
                    Vec::new()
                };
                return Ok((lam, derivs));
            }
            let sigmas: Vec<f64> = if heterogeneous {
                theta[..q].iter().map(|&t| t.exp()).collect()
            } else {
                vec![theta[0].exp(); q]
            };
            let psi = if heterogeneous { theta[q] } else { theta[1] };
            let qf = q as f64;
            let qm1 = (q - 1) as f64;
            let p_sig = expit(psi);
            let q_sig = expit(-psi);
            let rho = (-1.0 / qm1) + (qf / qm1) * p_sig;
            let drho_dpsi = (qf / qm1) * p_sig * q_sig;

            let one_m_rho = (1.0 - rho).max(1e-15);
            let mut lc = Mat::zeros(q, q);
            let mut dlc_drho = if need_derivs {
                Mat::zeros(q, q)
            } else {
                Mat::zeros(0, 0)
            };

            lc[(0, 0)] = 1.0;
            for i in 1..q {
                lc[(i, 0)] = rho;
            }
            if need_derivs {
                dlc_drho[(0, 0)] = 0.0;
                for i in 1..q {
                    dlc_drho[(i, 0)] = 1.0;
                }
            }
            for j in 1..q {
                let jf = j as f64;
                let jm1 = (j - 1) as f64;
                let a_j = (1.0 + jm1 * rho).max(1e-15);
                let b_j = (1.0 + jf * rho).max(1e-15);
                let d_j = (one_m_rho * b_j / a_j).sqrt();
                let r_j = (one_m_rho / (a_j * b_j)).sqrt();
                let alpha_j = rho * r_j;
                lc[(j, j)] = d_j;
                for i in (j + 1)..q {
                    lc[(i, j)] = alpha_j;
                }
                if need_derivs {
                    let dd_j = 0.5 * d_j * (-1.0 / one_m_rho + jf / b_j - jm1 / a_j);
                    let dalpha_j = r_j + 0.5 * alpha_j * (-1.0 / one_m_rho - jm1 / a_j - jf / b_j);
                    dlc_drho[(j, j)] = dd_j;
                    for i in (j + 1)..q {
                        dlc_drho[(i, j)] = dalpha_j;
                    }
                }
            }

            let mut lam = Mat::zeros(q, q);
            for j in 0..q {
                for i in j..q {
                    lam[(i, j)] = sigmas[i] * lc[(i, j)];
                }
            }
            let derivs = if need_derivs {
                let mut out = Vec::with_capacity(theta.len());
                if heterogeneous {
                    for row in 0..q {
                        let mut dm = Mat::zeros(q, q);
                        for j in 0..=row {
                            dm[(row, j)] = lam[(row, j)];
                        }
                        out.push(dm);
                    }
                } else {
                    out.push(lam.clone());
                }
                let mut d_psi = Mat::zeros(q, q);
                for j in 0..q {
                    for i in j..q {
                        d_psi[(i, j)] = sigmas[i] * dlc_drho[(i, j)] * drho_dpsi;
                    }
                }
                out.push(d_psi);
                out
            } else {
                Vec::new()
            };
            Ok((lam, derivs))
        }
        RandomCovStructure::Ar1 => {
            if q == 1 {
                let s0 = theta[0].exp();
                let mut lam = Mat::zeros(1, 1);
                lam[(0, 0)] = s0;
                let derivs = if need_derivs {
                    vec![lam.clone()]
                } else {
                    Vec::new()
                };
                return Ok((lam, derivs));
            }
            let sigma = theta[0].exp();
            let psi = theta[1];
            let rho = psi.tanh();
            let s = 1.0 / psi.cosh();
            let s2 = s * s;
            let rho2 = rho * rho;

            // Precompute powers rho^0, rho^1, ..., rho^{q-1}.
            let mut rho_pow = vec![1.0_f64; q];
            for k in 1..q {
                rho_pow[k] = rho_pow[k - 1] * rho;
            }

            let mut lam = Mat::zeros(q, q);
            for i in 0..q {
                lam[(i, 0)] = sigma * rho_pow[i];
                for j in 1..=i {
                    lam[(i, j)] = sigma * s * rho_pow[i - j];
                }
            }

            let derivs = if need_derivs {
                let d_sig = lam.clone();
                let mut d_psi = Mat::zeros(q, q);
                for i in 1..q {
                    d_psi[(i, 0)] = sigma * (i as f64) * rho_pow[i - 1] * s2;
                }
                for j in 1..q {
                    d_psi[(j, j)] = -sigma * rho * s;
                    for i in (j + 1)..q {
                        let lag = i - j;
                        d_psi[(i, j)] = sigma * s * rho_pow[lag - 1] * ((lag as f64) * s2 - rho2);
                    }
                }
                vec![d_sig, d_psi]
            } else {
                Vec::new()
            };
            Ok((lam, derivs))
        }
        RandomCovStructure::OrnsteinUhlenbeck => {
            if q == 1 {
                let s0 = theta[0].exp();
                let mut lam = Mat::zeros(1, 1);
                lam[(0, 0)] = s0;
                let derivs = if need_derivs {
                    vec![lam.clone()]
                } else {
                    Vec::new()
                };
                return Ok((lam, derivs));
            }
            let sigma = theta[0].exp();
            let alpha = theta[1].exp();
            let default_t: Vec<f64> = (0..q).map(|i| i as f64).collect();
            let ts = time_coords.unwrap_or(&default_t);

            let mut s_vec = vec![1.0_f64; q];
            let mut ratio_vec = vec![0.0_f64; q];
            for j in 1..q {
                let dt = ts[j] - ts[j - 1];
                let two_a_dt = 2.0 * alpha * dt;
                let rho_j = (-alpha * dt).exp();
                let s2 = (-(-two_a_dt).exp_m1()).max(1e-300);
                s_vec[j] = s2.sqrt();
                // Catch #133 #5: exact Taylor guard when 2 * alpha * dt < 1e-7.
                ratio_vec[j] = if two_a_dt < 1e-7 {
                    0.5 * (1.0 - alpha * dt)
                } else {
                    (alpha * dt * rho_j * rho_j) / s2
                };
            }

            let mut lam = Mat::zeros(q, q);
            for j in 0..q {
                for i in j..q {
                    let lag = ts[i] - ts[j];
                    lam[(i, j)] = sigma * s_vec[j] * (-alpha * lag).exp();
                }
            }

            let derivs = if need_derivs {
                let d_sig = lam.clone();
                let mut d_log_alpha = Mat::zeros(q, q);
                for j in 0..q {
                    for i in j..q {
                        let lag = ts[i] - ts[j];
                        d_log_alpha[(i, j)] = lam[(i, j)] * (ratio_vec[j] - alpha * lag);
                    }
                }
                vec![d_sig, d_log_alpha]
            } else {
                Vec::new()
            };
            Ok((lam, derivs))
        }
        RandomCovStructure::Toeplitz => {
            if q == 1 {
                let s0 = theta[0].exp();
                let mut lam = Mat::zeros(1, 1);
                lam[(0, 0)] = s0;
                let derivs = if need_derivs {
                    vec![lam.clone()]
                } else {
                    Vec::new()
                };
                return Ok((lam, derivs));
            }
            let sigma = theta[0].exp();
            // O(q^2) Durbin-Levinson + unit-triangular forward-substitution Cholesky (#131 §5.6).
            let mut kappa = vec![0.0_f64; q];
            let mut sech2 = vec![1.0_f64; q];
            for k in 1..q {
                let psi_k = theta[k];
                kappa[k] = psi_k.tanh();
                let ch = psi_k.cosh();
                sech2[k] = 1.0 / (ch * ch);
            }

            // phi[m][j] for 1 <= j <= m < q (1-indexed j in inner Vec of length m + 1).
            let mut phi: Vec<Vec<f64>> = vec![Vec::new(); q];
            let mut v = vec![1.0_f64; q];
            if q > 1 {
                phi[1] = vec![0.0, kappa[1]];
                v[1] = sech2[1];
                for m in 2..q {
                    let mut row_m = vec![0.0_f64; m + 1];
                    let km = kappa[m];
                    for j in 1..m {
                        row_m[j] = phi[m - 1][j] - km * phi[m - 1][m - j];
                    }
                    row_m[m] = km;
                    phi[m] = row_m;
                    v[m] = v[m - 1] * sech2[m];
                }
            }

            let mut l_t = Mat::zeros(q, q);
            for c in 0..q {
                l_t[(c, c)] = v[c].max(1e-300).sqrt();
                for m in (c + 1)..q {
                    let mut acc = 0.0_f64;
                    for j in 1..=(m - c) {
                        acc += phi[m][j] * l_t[(m - j, c)];
                    }
                    l_t[(m, c)] = acc;
                }
            }
            let lam = Mat::from_fn(q, q, |i, j| sigma * l_t[(i, j)]);

            let derivs = if need_derivs {
                let mut out = Vec::with_capacity(q);
                out.push(lam.clone());
                // Differentiate the O(q^2) recurrence wrt each psi_p (p = 1..q).
                for p_idx in 1..q {
                    let mut dphi: Vec<Vec<f64>> = vec![Vec::new(); q];
                    let mut dv = vec![0.0_f64; q];
                    let dkappa_p = sech2[p_idx];

                    dphi[1] = vec![0.0, if p_idx == 1 { dkappa_p } else { 0.0 }];
                    dv[1] = if p_idx == 1 {
                        -2.0 * sech2[1] * kappa[1]
                    } else {
                        0.0
                    };
                    for m in 2..q {
                        let mut drow = vec![0.0_f64; m + 1];
                        let km = kappa[m];
                        let dkm = if m == p_idx { dkappa_p } else { 0.0 };
                        for j in 1..m {
                            drow[j] =
                                dphi[m - 1][j] - dkm * phi[m - 1][m - j] - km * dphi[m - 1][m - j];
                        }
                        drow[m] = dkm;
                        dphi[m] = drow;
                        dv[m] = dv[m - 1] * sech2[m]
                            + if m == p_idx {
                                -2.0 * v[m - 1] * sech2[m] * kappa[m]
                            } else {
                                0.0
                            };
                    }

                    let mut dl_t = Mat::zeros(q, q);
                    for c in 0..q {
                        let sq_vc = l_t[(c, c)].max(1e-150);
                        dl_t[(c, c)] = dv[c] / (2.0 * sq_vc);
                        for m in (c + 1)..q {
                            let mut acc = 0.0_f64;
                            for j in 1..=(m - c) {
                                acc += dphi[m][j] * l_t[(m - j, c)] + phi[m][j] * dl_t[(m - j, c)];
                            }
                            dl_t[(m, c)] = acc;
                        }
                    }
                    let d_lam = Mat::from_fn(q, q, |i, j| sigma * dl_t[(i, j)]);
                    out.push(d_lam);
                }
                out
            } else {
                Vec::new()
            };
            Ok((lam, derivs))
        }
        RandomCovStructure::ReducedRank { rank } => {
            let mut lam = Mat::zeros(q, rank);
            let mut derivs = if need_derivs {
                Vec::with_capacity(theta.len())
            } else {
                Vec::new()
            };
            let mut idx = 0usize;
            for j in 0..rank {
                let diag_val = theta[idx].exp();
                lam[(j, j)] = diag_val;
                if need_derivs {
                    let mut dm = Mat::zeros(q, rank);
                    dm[(j, j)] = diag_val;
                    derivs.push(dm);
                }
                idx += 1;
                for i in (j + 1)..q {
                    lam[(i, j)] = theta[idx];
                    if need_derivs {
                        let mut dm = Mat::zeros(q, rank);
                        dm[(i, j)] = 1.0;
                        derivs.push(dm);
                    }
                    idx += 1;
                }
            }
            Ok((lam, derivs))
        }
    }
}
