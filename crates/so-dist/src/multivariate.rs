//! Multivariate and matrix-variate probability distributions backed by
//! `so-linalg` Cholesky factorizations and `so-special` special functions.
//!
//! Includes 8 distributions:
//! - [`MultivariateNormal`] (covariance & precision parameterizations, $O(d^2)$ log-pdf/sampling)
//! - [`MultivariateStudentT`]
//! - [`Dirichlet`]
//! - [`Multinomial`]
//! - [`Wishart`] (Bartlett decomposition exact sampler)
//! - [`InverseWishart`]
//! - [`LkjCorr`] (correlation matrix & PyMC/Stan Cholesky factor densities + $O(d^2)$ onion sampler)
//! - [`MatrixNormal`] (Cholesky-factored row/column covariances without Kronecker materialization)

use std::f64::consts::{LN_2, PI};

use serde::{Deserialize, Serialize};
use so_autodiff::{lower_tri_index, lower_tri_len};
use so_core::{
    SoError, SoResult, SoRng, validate_finite_slice, validate_non_empty, validate_positive,
};
use so_linalg::{
    CholeskySolver, Mat, MatRef, col_ref_from_slice, frobenius_norm, gram_xtx, kronecker,
    mat_ref_row_major, mat_to_row_major, validate_finite_mat,
};
use so_special::{digamma, lgamma, ln_binomial, ln_factorial, logsumexp};

use crate::continuous::{
    HALF_LN_2PI, sample_log_standard_gamma, sample_standard_beta, sample_standard_gamma,
};
use crate::discrete::sample_binomial_count;
use crate::traits::MultivariateDist;

/// Validate that a square matrix is symmetric within relative tolerance `1e-8`.
fn validate_symmetric_mat(name: &str, m: MatRef<'_, f64>) -> SoResult<()> {
    if m.nrows() == 0 || m.ncols() == 0 {
        return Err(SoError::InvalidInput(format!(
            "{name}: matrix must be non-empty"
        )));
    }
    if m.nrows() != m.ncols() {
        return Err(SoError::DimensionMismatch {
            context: format!("{name} (must be square)"),
            expected: m.nrows(),
            actual: m.ncols(),
        });
    }
    validate_finite_mat(name, m)?;
    let d = m.nrows();
    for j in 0..d {
        for i in (j + 1)..d {
            let a = m[(i, j)];
            let b = m[(j, i)];
            let tol = 1e-8 * a.abs().max(b.abs()).max(1.0);
            if (a - b).abs() > tol {
                return Err(SoError::InvalidInput(format!(
                    "{name}: matrix is not symmetric at ({i}, {j}): {a} != {b}"
                )));
            }
        }
    }
    Ok(())
}

/// Check symmetry of a square finite matrix without returning an error (for density support checks).
fn is_symmetric_mat(m: MatRef<'_, f64>) -> bool {
    let d = m.nrows();
    for j in 0..d {
        for i in (j + 1)..d {
            let a = m[(i, j)];
            let b = m[(j, i)];
            let tol = 1e-8 * a.abs().max(b.abs()).max(1.0);
            if (a - b).abs() > tol {
                return false;
            }
        }
    }
    true
}

/// Extract an explicit lower-triangular copy with exact `0.0` in the strictly upper triangle.
fn extract_lower_tri(l: MatRef<'_, f64>) -> Mat<f64> {
    let d = l.nrows();
    Mat::from_fn(d, d, |i, j| if j <= i { l[(i, j)] } else { 0.0 })
}

/// Forward substitution solving $L X = B$ for a lower-triangular matrix $L$.
fn solve_lower_tri_mat(l: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let d = l.nrows();
    let nrhs = rhs.ncols();
    let mut out = Mat::<f64>::zeros(d, nrhs);
    for col in 0..nrhs {
        for i in 0..d {
            let mut acc = rhs[(i, col)];
            for k in 0..i {
                acc -= l[(i, k)] * out[(k, col)];
            }
            out[(i, col)] = acc / l[(i, i)];
        }
    }
    out
}

/// Log multivariate gamma function $\ln \Gamma_d(a) = \frac{d(d-1)}{4}\ln\pi + \sum_{j=0}^{d-1} \ln\Gamma(a - j/2)$.
fn ln_multivariate_gamma(d: usize, a: f64) -> f64 {
    let df = d as f64;
    let mut sum = 0.25 * df * (df - 1.0) * PI.ln();
    for j in 0..d {
        sum += lgamma(a - 0.5 * (j as f64));
    }
    sum
}

/// Multivariate digamma function $\psi_d(a) = \sum_{j=0}^{d-1} \psi(a - j/2)$.
fn multivariate_digamma(d: usize, a: f64) -> f64 {
    let mut sum = 0.0_f64;
    for j in 0..d {
        sum += digamma(a - 0.5 * (j as f64));
    }
    sum
}

/// Draw a $d \times d$ lower-triangular Bartlett factor $A$ such that $A A^\top \sim \text{Wishart}(\nu, I_d)$.
fn sample_bartlett_factor(dim: usize, df: f64, rng: &mut SoRng) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(dim, dim);
    for i in 0..dim {
        let chi2_df = df - (i as f64);
        a[(i, i)] = (2.0 * sample_standard_gamma(0.5 * chi2_df, rng)).sqrt();
        for j in 0..i {
            a[(i, j)] = rng.standard_normal();
        }
    }
    a
}

// =============================================================================
// 1. MultivariateNormal
// =============================================================================

#[derive(Debug, Clone)]
enum MvnScale {
    Covariance { cov: Mat<f64>, chol: CholeskySolver },
    Precision { prec_chol: CholeskySolver },
}

/// Multivariate Normal distribution $\mathcal{N}_d(\mu, \Sigma)$ factored via Cholesky
/// ($\Sigma = L L^\top$ or precision $\Lambda = L_\Lambda L_\Lambda^\top$) for $O(d^2)$
/// log-density evaluation and sampling without matrix inversion.
#[derive(Debug, Clone)]
pub struct MultivariateNormal {
    mean: Vec<f64>,
    scale: MvnScale,
}

impl MultivariateNormal {
    /// Construct $\mathcal{N}_d(\mu, \Sigma)$ from mean vector and SPD covariance matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::SingularMatrix`]
    /// if `cov` is not symmetric positive definite or dimensions disagree.
    pub fn new(mean: Vec<f64>, cov: MatRef<'_, f64>) -> SoResult<Self> {
        validate_non_empty("mean", &mean)?;
        validate_finite_slice("mean", &mean)?;
        validate_symmetric_mat("cov", cov)?;
        if cov.nrows() != mean.len() {
            return Err(SoError::DimensionMismatch {
                context: "MultivariateNormal mean vs cov".to_owned(),
                expected: mean.len(),
                actual: cov.nrows(),
            });
        }
        let chol = CholeskySolver::factor(cov)?;
        Ok(Self {
            mean,
            scale: MvnScale::Covariance {
                cov: cov.to_owned_mat(),
                chol,
            },
        })
    }

    /// Construct $\mathcal{N}_d(\mu, \Lambda^{-1})$ directly from mean vector and SPD
    /// precision matrix $\Lambda = \Sigma^{-1}$ without inverting $\Lambda$ on the hot path.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::SingularMatrix`]
    /// if `precision` is not symmetric positive definite or dimensions disagree.
    pub fn from_precision(mean: Vec<f64>, precision: MatRef<'_, f64>) -> SoResult<Self> {
        validate_non_empty("mean", &mean)?;
        validate_finite_slice("mean", &mean)?;
        validate_symmetric_mat("precision", precision)?;
        if precision.nrows() != mean.len() {
            return Err(SoError::DimensionMismatch {
                context: "MultivariateNormal mean vs precision".to_owned(),
                expected: mean.len(),
                actual: precision.nrows(),
            });
        }
        let prec_chol = CholeskySolver::factor(precision)?;
        Ok(Self {
            mean,
            scale: MvnScale::Precision { prec_chol },
        })
    }

    /// Mean vector $\mu \in \mathbb{R}^d$.
    #[must_use]
    pub fn mean_slice(&self) -> &[f64] {
        &self.mean
    }

    /// Log-determinant of the covariance matrix $\ln |\Sigma|$.
    #[must_use]
    pub fn log_det_cov(&self) -> f64 {
        match &self.scale {
            MvnScale::Covariance { chol, .. } => chol.log_det(),
            MvnScale::Precision { prec_chol } => -prec_chol.log_det(),
        }
    }
}

impl MultivariateDist for MultivariateNormal {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let d = self.mean.len();
        if x.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "MultivariateNormal::log_pdf".to_owned(),
                expected: d,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let diff: Vec<f64> = x
            .iter()
            .zip(self.mean.iter())
            .map(|(&xi, &mi)| xi - mi)
            .collect();
        let (quad, log_det_cov) = match &self.scale {
            MvnScale::Covariance { chol, .. } => {
                let z = chol.solve_lower(col_ref_from_slice(&diff))?;
                let q: f64 = z.iter().map(|&zi| zi * zi).sum();
                (q, chol.log_det())
            }
            MvnScale::Precision { prec_chol } => {
                // d^T Lambda d = ||L_Lambda^T d||_2^2 where Lambda = L_Lambda L_Lambda^T.
                let l = prec_chol.lower_factor();
                let mut q = 0.0_f64;
                for j in 0..d {
                    let mut acc = 0.0_f64;
                    for (i, &di) in diff.iter().enumerate().skip(j) {
                        acc += l[(i, j)] * di;
                    }
                    q += acc * acc;
                }
                (q, -prec_chol.log_det())
            }
        };
        Ok(-0.5 * (2.0 * (d as f64) * HALF_LN_2PI + log_det_cov + quad))
    }

    fn mean(&self) -> Vec<f64> {
        self.mean.clone()
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        Ok(match &self.scale {
            MvnScale::Covariance { cov, .. } => Some(cov.clone()),
            MvnScale::Precision { prec_chol } => Some(prec_chol.inverse()?),
        })
    }

    fn entropy(&self) -> f64 {
        let d = self.mean.len() as f64;
        0.5 * (d * (1.0 + 2.0 * HALF_LN_2PI) + self.log_det_cov())
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        let d = self.mean.len();
        let mut z = Vec::with_capacity(d);
        for _ in 0..d {
            z.push(rng.standard_normal());
        }
        Ok(match &self.scale {
            MvnScale::Covariance { chol, .. } => {
                let l = chol.lower_factor();
                let mut out = self.mean.clone();
                for (i, slot) in out.iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (j, &zj) in z.iter().take(i + 1).enumerate() {
                        acc += l[(i, j)] * zj;
                    }
                    *slot += acc;
                }
                out
            }
            MvnScale::Precision { prec_chol } => {
                // Solve L_Lambda^T y = z via backward substitution => Cov(y) = Lambda^{-1}.
                let l = prec_chol.lower_factor();
                let mut y = vec![0.0_f64; d];
                for i in (0..d).rev() {
                    let mut acc = z[i];
                    for (k, &yk) in y.iter().enumerate().skip(i + 1) {
                        acc -= l[(k, i)] * yk;
                    }
                    y[i] = acc / l[(i, i)];
                }
                for (yi, &mi) in y.iter_mut().zip(self.mean.iter()) {
                    *yi += mi;
                }
                y
            }
        })
    }
}

// =============================================================================
// 2. MultivariateStudentT
// =============================================================================

/// Multivariate Student's $t$ distribution with location $\mu \in \mathbb{R}^d$,
/// SPD scale matrix $\Sigma$, and degrees of freedom $\nu > 0$.
#[derive(Debug, Clone)]
pub struct MultivariateStudentT {
    loc: Vec<f64>,
    scale: Mat<f64>,
    chol: CholeskySolver,
    df: f64,
}

impl MultivariateStudentT {
    /// Construct $\text{MVT}_d(\mu, \Sigma, \nu)$ with SPD `scale` and `df > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], [`SoError::InvalidInput`], or [`SoError::SingularMatrix`].
    pub fn new(loc: Vec<f64>, scale: MatRef<'_, f64>, df: f64) -> SoResult<Self> {
        validate_non_empty("loc", &loc)?;
        validate_finite_slice("loc", &loc)?;
        validate_symmetric_mat("scale", scale)?;
        validate_positive("df", df)?;
        if scale.nrows() != loc.len() {
            return Err(SoError::DimensionMismatch {
                context: "MultivariateStudentT loc vs scale".to_owned(),
                expected: loc.len(),
                actual: scale.nrows(),
            });
        }
        let chol = CholeskySolver::factor(scale)?;
        Ok(Self {
            loc,
            scale: scale.to_owned_mat(),
            chol,
            df,
        })
    }

    /// Location vector $\mu$.
    #[must_use]
    pub fn loc(&self) -> &[f64] {
        &self.loc
    }

    /// Scale matrix $\Sigma$.
    #[must_use]
    pub fn scale(&self) -> MatRef<'_, f64> {
        self.scale.as_ref()
    }

    /// Degrees of freedom $\nu > 0$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }
}

impl MultivariateDist for MultivariateStudentT {
    fn dim(&self) -> usize {
        self.loc.len()
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let d = self.loc.len();
        if x.len() != d {
            return Err(SoError::DimensionMismatch {
                context: "MultivariateStudentT::log_pdf".to_owned(),
                expected: d,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let diff: Vec<f64> = x
            .iter()
            .zip(self.loc.iter())
            .map(|(&xi, &mi)| xi - mi)
            .collect();
        let z = self.chol.solve_lower(col_ref_from_slice(&diff))?;
        let quad: f64 = z.iter().map(|&zi| zi * zi).sum();
        let df_f = d as f64;
        let half_nu_d = 0.5 * (self.df + df_f);
        Ok(lgamma(half_nu_d)
            - lgamma(0.5 * self.df)
            - 0.5 * df_f * (self.df * PI).ln()
            - 0.5 * self.chol.log_det()
            - half_nu_d * (quad / self.df).ln_1p())
    }

    fn mean(&self) -> Vec<f64> {
        if self.df > 1.0 {
            self.loc.clone()
        } else {
            vec![f64::NAN; self.loc.len()]
        }
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        Ok(if self.df > 2.0 {
            let factor = self.df / (self.df - 2.0);
            let d = self.loc.len();
            Some(Mat::from_fn(d, d, |i, j| factor * self.scale[(i, j)]))
        } else {
            None
        })
    }

    fn entropy(&self) -> f64 {
        let d = self.loc.len() as f64;
        let half_nu = 0.5 * self.df;
        let half_nu_d = 0.5 * (self.df + d);
        0.5 * self.chol.log_det() + 0.5 * d * (self.df * PI).ln() + lgamma(half_nu)
            - lgamma(half_nu_d)
            + half_nu_d * (digamma(half_nu_d) - digamma(half_nu))
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        let d = self.loc.len();
        let mut z = Vec::with_capacity(d);
        for _ in 0..d {
            z.push(rng.standard_normal());
        }
        let v = 2.0 * sample_standard_gamma(0.5 * self.df, rng);
        let mult = (self.df / v).sqrt();
        let l = self.chol.lower_factor();
        let mut out = self.loc.clone();
        for (i, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &zj) in z.iter().take(i + 1).enumerate() {
                acc += l[(i, j)] * zj;
            }
            *slot += mult * acc;
        }
        Ok(out)
    }
}

// =============================================================================
// 3. Dirichlet
// =============================================================================

/// Dirichlet distribution on the $(K - 1)$-simplex $\Delta^{K-1}$ with concentration
/// parameters $\alpha_1, \dots, \alpha_K > 0$ ($K \ge 2$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dirichlet {
    alpha: Vec<f64>,
}

impl Dirichlet {
    /// Construct $\text{Dirichlet}(\alpha)$ with `alpha.len() >= 2` and all $\alpha_i > 0$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid concentrations.
    pub fn new(alpha: Vec<f64>) -> SoResult<Self> {
        if alpha.len() < 2 {
            return Err(SoError::InvalidInput(format!(
                "Dirichlet requires at least 2 categories, got {}",
                alpha.len()
            )));
        }
        for (idx, &a) in alpha.iter().enumerate() {
            if !a.is_finite() {
                return Err(SoError::NonFiniteInput {
                    name: "alpha".to_owned(),
                    index: idx,
                });
            }
            if a <= 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Dirichlet alpha[{idx}] must be strictly positive, got {a}"
                )));
            }
        }
        Ok(Self { alpha })
    }

    /// Concentration vector $\alpha$.
    #[must_use]
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }
}

impl MultivariateDist for Dirichlet {
    fn dim(&self) -> usize {
        self.alpha.len()
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let k = self.alpha.len();
        if x.len() != k {
            return Err(SoError::DimensionMismatch {
                context: "Dirichlet::log_pdf".to_owned(),
                expected: k,
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let mut sum_x = 0.0_f64;
        for &xi in x {
            if xi < 0.0 {
                return Ok(f64::NEG_INFINITY);
            }
            sum_x += xi;
        }
        if (sum_x - 1.0).abs() > 1e-7 {
            return Ok(f64::NEG_INFINITY);
        }
        let alpha_sum: f64 = self.alpha.iter().sum();
        let mut log_norm = lgamma(alpha_sum);
        let mut kernel = 0.0_f64;
        let mut has_pos_inf = false;
        for (&ai, &xi) in self.alpha.iter().zip(x.iter()) {
            log_norm -= lgamma(ai);
            if xi == 0.0 {
                if ai > 1.0 {
                    return Ok(f64::NEG_INFINITY);
                } else if ai < 1.0 {
                    has_pos_inf = true;
                }
            } else {
                kernel += (ai - 1.0) * xi.ln();
            }
        }
        if has_pos_inf {
            Ok(f64::INFINITY)
        } else {
            Ok(log_norm + kernel)
        }
    }

    fn mean(&self) -> Vec<f64> {
        let alpha0: f64 = self.alpha.iter().sum();
        self.alpha.iter().map(|&a| a / alpha0).collect()
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        let k = self.alpha.len();
        let alpha0: f64 = self.alpha.iter().sum();
        let denom = alpha0 * alpha0 * (alpha0 + 1.0);
        Ok(Some(Mat::from_fn(k, k, |i, j| {
            let ai = self.alpha[i];
            let aj = self.alpha[j];
            if i == j {
                ai * (alpha0 - ai) / denom
            } else {
                -ai * aj / denom
            }
        })))
    }

    fn entropy(&self) -> f64 {
        let k = self.alpha.len() as f64;
        let alpha0: f64 = self.alpha.iter().sum();
        let log_b: f64 = self.alpha.iter().map(|&a| lgamma(a)).sum::<f64>() - lgamma(alpha0);
        let sum_term: f64 = self.alpha.iter().map(|&a| (a - 1.0) * digamma(a)).sum();
        log_b + (alpha0 - k) * digamma(alpha0) - sum_term
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        let k = self.alpha.len();
        let all_moderate = self.alpha.iter().all(|&a| a >= 0.1);
        if all_moderate {
            let mut g = Vec::with_capacity(k);
            let mut sum = 0.0_f64;
            for &a in &self.alpha {
                let gi = sample_standard_gamma(a, rng);
                sum += gi;
                g.push(gi);
            }
            if sum > 0.0 && sum.is_finite() {
                for gi in &mut g {
                    *gi /= sum;
                }
                return Ok(g);
            }
        }
        // Underflow-safe log-space Gamma normalization for tiny concentration parameters.
        let mut lg = Vec::with_capacity(k);
        for &a in &self.alpha {
            lg.push(sample_log_standard_gamma(a, rng));
        }
        let lse = logsumexp(&lg);
        Ok(lg.into_iter().map(|v| (v - lse).exp()).collect())
    }
}

// =============================================================================
// 4. Multinomial
// =============================================================================

/// Multinomial distribution for $n$ independent draws across $K$ categories
/// with probabilities $p_1, \dots, p_K$ ($\sum p_i = 1$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Multinomial {
    n: u64,
    probs: Vec<f64>,
}

impl Multinomial {
    /// Construct $\text{Multinomial}(n, p)$ with non-empty, non-negative `probs` summing to 1.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InsufficientObservations`], [`SoError::NonFiniteInput`],
    /// or [`SoError::InvalidInput`] on invalid probabilities.
    pub fn new(n: u64, probs: Vec<f64>) -> SoResult<Self> {
        validate_non_empty("probs", &probs)?;
        validate_finite_slice("probs", &probs)?;
        let mut sum = 0.0_f64;
        for (idx, &pi) in probs.iter().enumerate() {
            if pi < 0.0 {
                return Err(SoError::InvalidInput(format!(
                    "Multinomial probs[{idx}] must be non-negative, got {pi}"
                )));
            }
            sum += pi;
        }
        if (sum - 1.0).abs() > 1e-7 {
            return Err(SoError::InvalidInput(format!(
                "Multinomial probabilities must sum to 1, got {sum}"
            )));
        }
        let normalized = probs.into_iter().map(|pi| pi / sum).collect();
        Ok(Self {
            n,
            probs: normalized,
        })
    }

    /// Number of trials $n$.
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// Category probabilities $(p_0, \dots, p_{K-1})$.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// Exact integer-count log-PMF $\ln P(X = \text{counts})$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] if `counts.len() != self.dim()`.
    pub fn log_pmf(&self, counts: &[u64]) -> SoResult<f64> {
        if counts.len() != self.probs.len() {
            return Err(SoError::DimensionMismatch {
                context: "Multinomial::log_pmf".to_owned(),
                expected: self.probs.len(),
                actual: counts.len(),
            });
        }
        let mut total = 0u64;
        for &c in counts {
            total = total.saturating_add(c);
        }
        if total != self.n {
            return Ok(f64::NEG_INFINITY);
        }
        let mut acc = ln_factorial(self.n);
        for (&c, &p) in counts.iter().zip(self.probs.iter()) {
            acc -= ln_factorial(c);
            if c > 0 {
                if p == 0.0 {
                    return Ok(f64::NEG_INFINITY);
                }
                acc += (c as f64) * p.ln();
            }
        }
        Ok(acc)
    }

    /// Draw integer count vector summing to $n$ via exact sequential Binomial conditioning.
    pub fn sample_counts(&self, rng: &mut SoRng) -> Vec<u64> {
        let k = self.probs.len();
        let mut out = vec![0u64; k];
        let mut rem_n = self.n;
        let mut rem_p = 1.0_f64;
        for (slot, &pi) in out[..(k - 1)].iter_mut().zip(self.probs[..(k - 1)].iter()) {
            if rem_n == 0 {
                break;
            }
            if pi <= 0.0 {
                continue;
            }
            let cond_p = (pi / rem_p).clamp(0.0, 1.0);
            let draw = sample_binomial_count(rem_n, cond_p, rng);
            *slot = draw;
            rem_n -= draw;
            rem_p = (rem_p - pi).max(0.0);
        }
        out[k - 1] = rem_n;
        out
    }
}

impl MultivariateDist for Multinomial {
    fn dim(&self) -> usize {
        self.probs.len()
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        if x.len() != self.probs.len() {
            return Err(SoError::DimensionMismatch {
                context: "Multinomial::log_pdf".to_owned(),
                expected: self.probs.len(),
                actual: x.len(),
            });
        }
        validate_finite_slice("x", x)?;
        let mut counts = Vec::with_capacity(x.len());
        for &xi in x {
            if xi < -1e-9 || (xi - xi.round()).abs() > 1e-9 {
                return Ok(f64::NEG_INFINITY);
            }
            counts.push(xi.round().max(0.0) as u64);
        }
        self.log_pmf(&counts)
    }

    fn mean(&self) -> Vec<f64> {
        let nf = self.n as f64;
        self.probs.iter().map(|&p| nf * p).collect()
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        let k = self.probs.len();
        let nf = self.n as f64;
        Ok(Some(Mat::from_fn(k, k, |i, j| {
            let pi = self.probs[i];
            let pj = self.probs[j];
            if i == j {
                nf * pi * (1.0 - pi)
            } else {
                -nf * pi * pj
            }
        })))
    }

    fn entropy(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let nf = self.n as f64;
        let mut h = -ln_factorial(self.n);
        for &p in &self.probs {
            if p > 0.0 {
                h -= nf * p * p.ln();
                if p < 1.0 {
                    // Add E[ln(X_i!)] where X_i ~ Binomial(n, p) around the marginal mode.
                    let mode = (((self.n + 1) as f64) * p).floor() as u64;
                    let mode = mode.min(self.n);
                    let ln_p = p.ln();
                    let ln_q = (-p).ln_1p();
                    let term_at = |c: u64| -> f64 {
                        let lp = ln_binomial(self.n, c)
                            + (c as f64) * ln_p
                            + ((self.n - c) as f64) * ln_q;
                        lp.exp() * ln_factorial(c)
                    };
                    let mut sum_i = term_at(mode);
                    let mut c = mode;
                    while c > 0 {
                        c -= 1;
                        let t = term_at(c);
                        sum_i += t;
                        if t <= f64::EPSILON * sum_i && (mode - c) > 2 {
                            break;
                        }
                    }
                    for c in (mode + 1)..=self.n {
                        let t = term_at(c);
                        sum_i += t;
                        if t <= f64::EPSILON * sum_i && (c - mode) > 2 {
                            break;
                        }
                    }
                    h += sum_i;
                } else {
                    h += ln_factorial(self.n);
                }
            }
        }
        h.max(0.0)
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(self
            .sample_counts(rng)
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
}

// =============================================================================
// 5. Wishart
// =============================================================================

/// Wishart distribution $\mathcal{W}_d(\nu, V)$ over $d \times d$ symmetric positive
/// definite matrices with degrees of freedom $\nu > d - 1$ and SPD scale matrix $V$.
///
/// Sampling uses Bartlett's exact lower-triangular decomposition.
#[derive(Debug, Clone)]
pub struct Wishart {
    df: f64,
    scale: Mat<f64>,
    chol: CholeskySolver,
}

impl Wishart {
    /// Construct $\mathcal{W}_d(\nu, V)$ with SPD `scale` ($d \times d$) and `df > d - 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn new(df: f64, scale: MatRef<'_, f64>) -> SoResult<Self> {
        validate_symmetric_mat("scale", scale)?;
        let d = scale.nrows();
        validate_positive("df", df)?;
        if df <= (d as f64) - 1.0 {
            return Err(SoError::InvalidInput(format!(
                "Wishart requires df > dim - 1 ({}), got {df}",
                d - 1
            )));
        }
        let chol = CholeskySolver::factor(scale)?;
        Ok(Self {
            df,
            scale: scale.to_owned_mat(),
            chol,
        })
    }

    /// Degrees of freedom $\nu > d - 1$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Matrix order $d$.
    #[must_use]
    pub fn matrix_dim(&self) -> usize {
        self.scale.nrows()
    }

    /// Scale matrix $V$.
    #[must_use]
    pub fn scale(&self) -> MatRef<'_, f64> {
        self.scale.as_ref()
    }

    /// Matrix-native log-density $\ln f(X)$ for a $d \times d$ matrix $X$.
    ///
    /// Returns `Ok(f64::NEG_INFINITY)` if $X$ is not symmetric positive definite.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x` has
    /// wrong dimensions or non-finite entries.
    pub fn log_pdf_mat(&self, x: MatRef<'_, f64>) -> SoResult<f64> {
        let d = self.scale.nrows();
        if x.nrows() != d || x.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: format!("Wishart::log_pdf_mat (expected {d}x{d})"),
                expected: d * d,
                actual: x.nrows().saturating_mul(x.ncols()),
            });
        }
        validate_finite_mat("x", x)?;
        if !is_symmetric_mat(x) {
            return Ok(f64::NEG_INFINITY);
        }
        let Ok(x_chol) = CholeskySolver::factor(x) else {
            return Ok(f64::NEG_INFINITY);
        };
        let lx = extract_lower_tri(x_chol.lower_factor());
        let lv_inv_lx = self.chol.solve_lower_mat(lx.as_ref())?;
        let tr = frobenius_norm(lv_inv_lx.as_ref())?.powi(2);
        let df_f = d as f64;
        Ok(0.5 * (self.df - df_f - 1.0) * x_chol.log_det()
            - 0.5 * tr
            - 0.5 * self.df * df_f * LN_2
            - 0.5 * self.df * self.chol.log_det()
            - ln_multivariate_gamma(d, 0.5 * self.df))
    }

    /// Exact mean matrix $E\[W\] = \nu V$.
    #[must_use]
    pub fn mean_mat(&self) -> Mat<f64> {
        let d = self.scale.nrows();
        Mat::from_fn(d, d, |i, j| self.df * self.scale[(i, j)])
    }

    /// Draw a $d \times d$ SPD matrix via Bartlett decomposition $W = (L_V A)(L_V A)^\top$.
    pub fn sample_mat(&self, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let d = self.scale.nrows();
        let a = sample_bartlett_factor(d, self.df, rng);
        let lv = self.chol.lower_factor();
        let mut b = Mat::<f64>::zeros(d, d);
        for i in 0..d {
            for j in 0..=i {
                let mut acc = 0.0_f64;
                for k in j..=i {
                    acc += lv[(i, k)] * a[(k, j)];
                }
                b[(i, j)] = acc;
            }
        }
        gram_xtx(b.as_ref().transpose())
    }
}

impl MultivariateDist for Wishart {
    fn dim(&self) -> usize {
        let d = self.scale.nrows();
        d * d
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let d = self.scale.nrows();
        let mat = mat_ref_row_major(x, d, d)?;
        self.log_pdf_mat(mat)
    }

    fn mean(&self) -> Vec<f64> {
        mat_to_row_major(self.mean_mat().as_ref())
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        let d = self.scale.nrows();
        let n = d * d;
        Ok(Some(Mat::from_fn(n, n, |r, c| {
            let (i, j) = (r / d, r % d);
            let (k, l) = (c / d, c % d);
            self.df
                * (self.scale[(i, k)] * self.scale[(j, l)]
                    + self.scale[(i, l)] * self.scale[(j, k)])
        })))
    }

    fn entropy(&self) -> f64 {
        let d = self.scale.nrows();
        let df_f = d as f64;
        0.5 * (df_f + 1.0) * self.chol.log_det()
            + 0.5 * df_f * (df_f + 1.0) * LN_2
            + ln_multivariate_gamma(d, 0.5 * self.df)
            - 0.5 * (self.df - df_f - 1.0) * multivariate_digamma(d, 0.5 * self.df)
            + 0.5 * self.df * df_f
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.sample_mat(rng)?.as_ref()))
    }
}

// =============================================================================
// 6. InverseWishart
// =============================================================================

/// Inverse-Wishart distribution $\mathcal{W}_d^{-1}(\nu, \Psi)$ over $d \times d$
/// SPD matrices with degrees of freedom $\nu > d - 1$ and SPD scale matrix $\Psi$.
#[derive(Debug, Clone)]
pub struct InverseWishart {
    df: f64,
    scale: Mat<f64>,
    chol: CholeskySolver,
}

impl InverseWishart {
    /// Construct $\mathcal{W}_d^{-1}(\nu, \Psi)$ with SPD `scale` ($d \times d$) and `df > d - 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn new(df: f64, scale: MatRef<'_, f64>) -> SoResult<Self> {
        validate_symmetric_mat("scale", scale)?;
        let d = scale.nrows();
        validate_positive("df", df)?;
        if df <= (d as f64) - 1.0 {
            return Err(SoError::InvalidInput(format!(
                "InverseWishart requires df > dim - 1 ({}), got {df}",
                d - 1
            )));
        }
        let chol = CholeskySolver::factor(scale)?;
        Ok(Self {
            df,
            scale: scale.to_owned_mat(),
            chol,
        })
    }

    /// Degrees of freedom $\nu > d - 1$.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// Matrix order $d$.
    #[must_use]
    pub fn matrix_dim(&self) -> usize {
        self.scale.nrows()
    }

    /// Scale matrix $\Psi$.
    #[must_use]
    pub fn scale(&self) -> MatRef<'_, f64> {
        self.scale.as_ref()
    }

    /// Matrix-native log-density $\ln f(X)$ for a $d \times d$ matrix $X$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x` has
    /// wrong dimensions or non-finite entries.
    pub fn log_pdf_mat(&self, x: MatRef<'_, f64>) -> SoResult<f64> {
        let d = self.scale.nrows();
        if x.nrows() != d || x.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: format!("InverseWishart::log_pdf_mat (expected {d}x{d})"),
                expected: d * d,
                actual: x.nrows().saturating_mul(x.ncols()),
            });
        }
        validate_finite_mat("x", x)?;
        if !is_symmetric_mat(x) {
            return Ok(f64::NEG_INFINITY);
        }
        let Ok(x_chol) = CholeskySolver::factor(x) else {
            return Ok(f64::NEG_INFINITY);
        };
        let l_psi = extract_lower_tri(self.chol.lower_factor());
        let lx_inv_lpsi = x_chol.solve_lower_mat(l_psi.as_ref())?;
        let tr = frobenius_norm(lx_inv_lpsi.as_ref())?.powi(2);
        let df_f = d as f64;
        Ok(0.5 * self.df * self.chol.log_det()
            - 0.5 * self.df * df_f * LN_2
            - ln_multivariate_gamma(d, 0.5 * self.df)
            - 0.5 * (self.df + df_f + 1.0) * x_chol.log_det()
            - 0.5 * tr)
    }

    /// Exact mean matrix $E\[X\] = \Psi / (\nu - d - 1)$ when $\nu > d + 1$, else `None`.
    #[must_use]
    pub fn mean_mat(&self) -> Option<Mat<f64>> {
        let d = self.scale.nrows();
        let denom = self.df - (d as f64) - 1.0;
        if denom > 0.0 {
            Some(Mat::from_fn(d, d, |i, j| self.scale[(i, j)] / denom))
        } else {
            None
        }
    }

    /// Draw a $d \times d$ SPD matrix without inverting $\Psi$: solve $A C = L_\Psi^\top$
    /// for Bartlett factor $A$ and return $C^\top C$.
    pub fn sample_mat(&self, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let d = self.scale.nrows();
        let a = sample_bartlett_factor(d, self.df, rng);
        let l_psi = extract_lower_tri(self.chol.lower_factor());
        let c = solve_lower_tri_mat(a.as_ref(), l_psi.as_ref().transpose());
        gram_xtx(c.as_ref())
    }
}

impl MultivariateDist for InverseWishart {
    fn dim(&self) -> usize {
        let d = self.scale.nrows();
        d * d
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let d = self.scale.nrows();
        let mat = mat_ref_row_major(x, d, d)?;
        self.log_pdf_mat(mat)
    }

    fn mean(&self) -> Vec<f64> {
        match self.mean_mat() {
            Some(m) => mat_to_row_major(m.as_ref()),
            None => vec![f64::NAN; self.dim()],
        }
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        let d = self.scale.nrows();
        let df_f = d as f64;
        if self.df <= df_f + 3.0 {
            return Ok(None);
        }
        let a1 = self.df - df_f;
        let a2 = self.df - df_f - 1.0;
        let a3 = self.df - df_f - 3.0;
        let denom = a1 * a2 * a2 * a3;
        let n = d * d;
        Ok(Some(Mat::from_fn(n, n, |r, c| {
            let (i, j) = (r / d, r % d);
            let (k, l) = (c / d, c % d);
            let num = 2.0 * self.scale[(i, j)] * self.scale[(k, l)]
                + a2 * (self.scale[(i, k)] * self.scale[(j, l)]
                    + self.scale[(i, l)] * self.scale[(j, k)]);
            num / denom
        })))
    }

    fn entropy(&self) -> f64 {
        let d = self.scale.nrows();
        let df_f = d as f64;
        0.5 * (df_f + 1.0) * self.chol.log_det() - 0.5 * df_f * (df_f + 1.0) * LN_2
            + ln_multivariate_gamma(d, 0.5 * self.df)
            - 0.5 * (self.df + df_f + 1.0) * multivariate_digamma(d, 0.5 * self.df)
            + 0.5 * self.df * df_f
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.sample_mat(rng)?.as_ref()))
    }
}

// =============================================================================
// 7. LkjCorr (Lewandowski-Kurowicka-Joe Correlation Prior)
// =============================================================================

/// Lewandowski-Kurowicka-Joe (LKJ) prior over $d \times d$ correlation matrices
/// ($d \ge 2$, concentration $\eta > 0$).
///
/// Provides exact normalized log-densities on both:
/// - Correlation matrices $R$: $\ln p_R(R) = \ln c_d(\eta) + (\eta - 1)\ln|R|$
/// - Cholesky factors $L$ ($L L^\top = R$, matching Stan/PyMC):
///   $\ln p_L(L) = \ln c_d(\eta) + \sum_{i=1}^{d-1} (2\eta - 2 + d - 1 - i)\ln L_{ii}$
///   which equals $\ln p_R(L L^\top) + \ln\left|\det \frac{\partial R}{\partial L}\right|$ identically.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LkjCorr {
    dim: usize,
    eta: f64,
}

impl LkjCorr {
    /// Construct $\text{LKJ}(\text{dim}, \eta)$ with `dim >= 2` and `eta > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] or [`SoError::NonFiniteInput`] on invalid parameters.
    pub fn new(dim: usize, eta: f64) -> SoResult<Self> {
        if dim < 2 {
            return Err(SoError::InvalidInput(format!(
                "LkjCorr requires dim >= 2, got {dim}"
            )));
        }
        validate_positive("eta", eta)?;
        Ok(Self { dim, eta })
    }

    /// Correlation matrix dimension $d \ge 2$.
    #[must_use]
    pub const fn matrix_dim(&self) -> usize {
        self.dim
    }

    /// Concentration parameter $\eta > 0$ ($\eta = 1$ uniform over correlation matrices).
    #[must_use]
    pub const fn eta(&self) -> f64 {
        self.eta
    }

    /// Exact log normalizing constant $\ln c_d(\eta)$.
    #[must_use]
    pub fn log_normalizer(&self) -> f64 {
        let d = self.dim;
        let df = d as f64;
        let mut acc = -0.25 * df * (df - 1.0) * PI.ln();
        let top = lgamma(self.eta + 0.5 * (df - 1.0));
        for i in 1..d {
            acc += top - lgamma(self.eta + 0.5 * ((d - 1 - i) as f64));
        }
        acc
    }

    /// Log-density $\ln p_R(R)$ on a $d \times d$ correlation matrix $R$.
    ///
    /// Returns `Ok(f64::NEG_INFINITY)` if $R$ is not a valid SPD correlation matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid shape/NaN.
    pub fn log_pdf_mat(&self, r: MatRef<'_, f64>) -> SoResult<f64> {
        let d = self.dim;
        if r.nrows() != d || r.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: format!("LkjCorr::log_pdf_mat (expected {d}x{d})"),
                expected: d * d,
                actual: r.nrows().saturating_mul(r.ncols()),
            });
        }
        validate_finite_mat("r", r)?;
        if !is_symmetric_mat(r) {
            return Ok(f64::NEG_INFINITY);
        }
        for i in 0..d {
            if (r[(i, i)] - 1.0).abs() > 1e-7 {
                return Ok(f64::NEG_INFINITY);
            }
        }
        let Ok(chol) = CholeskySolver::factor(r) else {
            return Ok(f64::NEG_INFINITY);
        };
        Ok(self.log_normalizer() + (self.eta - 1.0) * chol.log_det())
    }

    /// Exact Cholesky-space log-density $\ln p_L(L)$ for a $d \times d$ lower-triangular
    /// unit-row-norm Cholesky correlation factor $L$ (matching Stan/PyMC `LKJCholesky`).
    ///
    /// Satisfies $\ln p_L(L) = \ln p_R(L L^\top) + \sum_{i=1}^{d-1} (d - 1 - i) \ln L_{ii}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid shape/NaN.
    pub fn log_pdf_cholesky(&self, l: MatRef<'_, f64>) -> SoResult<f64> {
        let d = self.dim;
        if l.nrows() != d || l.ncols() != d {
            return Err(SoError::DimensionMismatch {
                context: format!("LkjCorr::log_pdf_cholesky (expected {d}x{d})"),
                expected: d * d,
                actual: l.nrows().saturating_mul(l.ncols()),
            });
        }
        validate_finite_mat("l", l)?;
        for i in 0..d {
            for j in (i + 1)..d {
                if l[(i, j)].abs() > 1e-7 {
                    return Ok(f64::NEG_INFINITY);
                }
            }
            if l[(i, i)] <= 0.0 {
                return Ok(f64::NEG_INFINITY);
            }
            let mut row_norm_sq = 0.0_f64;
            for j in 0..=i {
                row_norm_sq += l[(i, j)] * l[(i, j)];
            }
            if (row_norm_sq - 1.0).abs() > 1e-7 {
                return Ok(f64::NEG_INFINITY);
            }
        }
        let mut acc = self.log_normalizer();
        for i in 1..d {
            let exp = 2.0 * self.eta - 2.0 + ((d - 1 - i) as f64);
            acc += exp * l[(i, i)].ln();
        }
        Ok(acc)
    }

    /// Exact Cholesky-space log-density directly on a packed row-major lower-triangular
    /// vector (length `d(d+1)/2`, matching [`crate::Bijector::CholeskyCorr`]).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid shape/NaN.
    pub fn log_pdf_cholesky_packed(&self, packed: &[f64]) -> SoResult<f64> {
        let d = self.dim;
        let expected = lower_tri_len(d);
        if packed.len() != expected {
            return Err(SoError::DimensionMismatch {
                context: format!("LkjCorr(dim={d})::log_pdf_cholesky_packed"),
                expected,
                actual: packed.len(),
            });
        }
        validate_finite_slice("packed", packed)?;
        for i in 0..d {
            if packed[lower_tri_index(i, i)] <= 0.0 {
                return Ok(f64::NEG_INFINITY);
            }
            let mut row_norm_sq = 0.0_f64;
            for j in 0..=i {
                let v = packed[lower_tri_index(i, j)];
                row_norm_sq += v * v;
            }
            if (row_norm_sq - 1.0).abs() > 1e-7 {
                return Ok(f64::NEG_INFINITY);
            }
        }
        let mut acc = self.log_normalizer();
        for i in 1..d {
            let exp = 2.0 * self.eta - 2.0 + ((d - 1 - i) as f64);
            acc += exp * packed[lower_tri_index(i, i)].ln();
        }
        Ok(acc)
    }

    /// Draw an exact $d \times d$ LKJ Cholesky correlation factor $L$ ($L L^\top = R$)
    /// in $O(d^2)$ time via independent row-ball Beta-sphere sampling (LKJ 2009).
    pub fn sample_cholesky(&self, rng: &mut SoRng) -> Mat<f64> {
        let d = self.dim;
        let mut l = Mat::<f64>::zeros(d, d);
        l[(0, 0)] = 1.0;
        let mut dir = Vec::with_capacity(d);
        for i in 1..d {
            let beta_i = self.eta + 0.5 * ((d - 1 - i) as f64);
            let r_sq = sample_standard_beta(0.5 * (i as f64), beta_i, rng);
            let radius = r_sq.sqrt();
            dir.clear();
            let mut norm_sq = 0.0_f64;
            for _ in 0..i {
                let g = rng.standard_normal();
                norm_sq += g * g;
                dir.push(g);
            }
            let inv_norm = if norm_sq > 0.0 {
                radius / norm_sq.sqrt()
            } else {
                0.0
            };
            for (j, &dj) in dir.iter().enumerate() {
                l[(i, j)] = dj * inv_norm;
            }
            l[(i, i)] = (1.0 - r_sq).max(0.0).sqrt();
        }
        l
    }

    /// Draw an exact $d \times d$ LKJ correlation matrix $R = L L^\top$.
    pub fn sample_mat(&self, rng: &mut SoRng) -> SoResult<Mat<f64>> {
        let l = self.sample_cholesky(rng);
        let mut r = gram_xtx(l.as_ref().transpose())?;
        for i in 0..self.dim {
            r[(i, i)] = 1.0;
        }
        Ok(r)
    }
}

impl MultivariateDist for LkjCorr {
    fn dim(&self) -> usize {
        self.dim * self.dim
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let mat = mat_ref_row_major(x, self.dim, self.dim)?;
        self.log_pdf_mat(mat)
    }

    fn mean(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.dim * self.dim];
        for i in 0..self.dim {
            out[i * self.dim + i] = 1.0;
        }
        out
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        let d = self.dim;
        let n = d * d;
        // Marginal off-diagonal correlation variance = 1 / (2*eta + d - 1);
        // distinct unordered pairs are uncorrelated by sign-flip symmetry.
        let off_var = 1.0 / (2.0 * self.eta + (d as f64) - 1.0);
        Ok(Some(Mat::from_fn(n, n, |r, c| {
            let (i, j) = (r / d, r % d);
            let (k, l) = (c / d, c % d);
            if i != j && ((i == k && j == l) || (i == l && j == k)) {
                off_var
            } else {
                0.0
            }
        })))
    }

    fn entropy(&self) -> f64 {
        let d = self.dim;
        let df = d as f64;
        let top = digamma(self.eta + 0.5 * (df - 1.0));
        let mut e_log_det = 0.0_f64;
        for i in 1..d {
            e_log_det += digamma(self.eta + 0.5 * ((d - 1 - i) as f64)) - top;
        }
        -self.log_normalizer() - (self.eta - 1.0) * e_log_det
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.sample_mat(rng)?.as_ref()))
    }
}

// =============================================================================
// 8. MatrixNormal
// =============================================================================

/// Matrix Normal distribution $\mathcal{MN}_{n \times p}(M, U, V)$ with mean matrix
/// $M \in \mathbb{R}^{n \times p}$, SPD row covariance $U \in \mathbb{R}^{n \times n}$,
/// and SPD column covariance $V \in \mathbb{R}^{p \times p}$.
///
/// Under row-major vectorization, $\operatorname{vec}_{\text{row}}(X) \sim \mathcal{N}_{np}(\operatorname{vec}_{\text{row}}(M), U \otimes V)$,
/// while density evaluation and sampling operate directly via Cholesky factors
/// $L_U, L_V$ in $O(n^2 p + n p^2)$ time without forming $U \otimes V$.
#[derive(Debug, Clone)]
pub struct MatrixNormal {
    mean: Mat<f64>,
    row_cov: Mat<f64>,
    col_cov: Mat<f64>,
    u_chol: CholeskySolver,
    v_chol: CholeskySolver,
}

impl MatrixNormal {
    /// Construct $\mathcal{MN}_{n \times p}(M, U, V)$ with SPD `row_cov` ($n \times n$)
    /// and SPD `col_cov` ($p \times p$).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`], [`SoError::DimensionMismatch`],
    /// [`SoError::NonFiniteInput`], or [`SoError::SingularMatrix`].
    pub fn new(
        mean: MatRef<'_, f64>,
        row_cov: MatRef<'_, f64>,
        col_cov: MatRef<'_, f64>,
    ) -> SoResult<Self> {
        if mean.nrows() == 0 || mean.ncols() == 0 {
            return Err(SoError::InvalidInput(
                "MatrixNormal mean must be non-empty".to_owned(),
            ));
        }
        validate_finite_mat("mean", mean)?;
        validate_symmetric_mat("row_cov", row_cov)?;
        validate_symmetric_mat("col_cov", col_cov)?;
        if row_cov.nrows() != mean.nrows() {
            return Err(SoError::DimensionMismatch {
                context: "MatrixNormal row_cov vs mean.nrows".to_owned(),
                expected: mean.nrows(),
                actual: row_cov.nrows(),
            });
        }
        if col_cov.nrows() != mean.ncols() {
            return Err(SoError::DimensionMismatch {
                context: "MatrixNormal col_cov vs mean.ncols".to_owned(),
                expected: mean.ncols(),
                actual: col_cov.nrows(),
            });
        }
        let u_chol = CholeskySolver::factor(row_cov)?;
        let v_chol = CholeskySolver::factor(col_cov)?;
        Ok(Self {
            mean: mean.to_owned_mat(),
            row_cov: row_cov.to_owned_mat(),
            col_cov: col_cov.to_owned_mat(),
            u_chol,
            v_chol,
        })
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.mean.nrows(), self.mean.ncols())
    }

    /// Mean matrix $M$.
    #[must_use]
    pub fn mean_mat(&self) -> MatRef<'_, f64> {
        self.mean.as_ref()
    }

    /// Row covariance matrix $U$.
    #[must_use]
    pub fn row_cov(&self) -> MatRef<'_, f64> {
        self.row_cov.as_ref()
    }

    /// Column covariance matrix $V$.
    #[must_use]
    pub fn col_cov(&self) -> MatRef<'_, f64> {
        self.col_cov.as_ref()
    }

    /// Matrix-native log-density $\ln f(X)$ via $O(n^2 p + n p^2)$ triangular solves.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] on invalid `x`.
    pub fn log_pdf_mat(&self, x: MatRef<'_, f64>) -> SoResult<f64> {
        let (n, p) = self.shape();
        if x.nrows() != n || x.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: format!("MatrixNormal::log_pdf_mat (expected {n}x{p})"),
                expected: n * p,
                actual: x.nrows().saturating_mul(x.ncols()),
            });
        }
        validate_finite_mat("x", x)?;
        let diff = Mat::from_fn(n, p, |i, j| x[(i, j)] - self.mean[(i, j)]);
        let a = self.u_chol.solve_lower_mat(diff.as_ref())?;
        let b = self.v_chol.solve_lower_mat(a.as_ref().transpose())?;
        let quad = frobenius_norm(b.as_ref())?.powi(2);
        let nf = n as f64;
        let pf = p as f64;
        Ok(-0.5
            * (2.0 * nf * pf * HALF_LN_2PI
                + pf * self.u_chol.log_det()
                + nf * self.v_chol.log_det()
                + quad))
    }

    /// Draw an $n \times p$ matrix $X = M + L_U Z L_V^\top$ with $Z_{ij} \sim \mathcal{N}(0, 1)$.
    pub fn sample_mat(&self, rng: &mut SoRng) -> Mat<f64> {
        let (n, p) = self.shape();
        let z = Mat::from_fn(n, p, |_, _| rng.standard_normal());
        let lu = self.u_chol.lower_factor();
        let lv = self.v_chol.lower_factor();
        let mut t = Mat::<f64>::zeros(n, p);
        for c in 0..p {
            for i in 0..n {
                let mut acc = 0.0_f64;
                for k in 0..=i {
                    acc += lu[(i, k)] * z[(k, c)];
                }
                t[(i, c)] = acc;
            }
        }
        let mut out = self.mean.clone();
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0.0_f64;
                for c in 0..=j {
                    acc += t[(i, c)] * lv[(j, c)];
                }
                out[(i, j)] += acc;
            }
        }
        out
    }
}

impl MultivariateDist for MatrixNormal {
    fn dim(&self) -> usize {
        self.mean.nrows() * self.mean.ncols()
    }

    fn log_pdf(&self, x: &[f64]) -> SoResult<f64> {
        let (n, p) = self.shape();
        let mat = mat_ref_row_major(x, n, p)?;
        self.log_pdf_mat(mat)
    }

    fn mean(&self) -> Vec<f64> {
        mat_to_row_major(self.mean.as_ref())
    }

    fn cov(&self) -> SoResult<Option<Mat<f64>>> {
        Ok(Some(kronecker(
            self.row_cov.as_ref(),
            self.col_cov.as_ref(),
        )?))
    }

    fn entropy(&self) -> f64 {
        let (n, p) = self.shape();
        let nf = n as f64;
        let pf = p as f64;
        0.5 * (nf * pf * (1.0 + 2.0 * HALF_LN_2PI)
            + pf * self.u_chol.log_det()
            + nf * self.v_chol.log_det())
    }

    fn sample(&self, rng: &mut SoRng) -> SoResult<Vec<f64>> {
        Ok(mat_to_row_major(self.sample_mat(rng).as_ref()))
    }
}
