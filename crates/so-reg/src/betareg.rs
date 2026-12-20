//! Ferrari & Cribari-Neto (2004) Beta regression for continuous proportions $y \in (0, 1)$.
//!
//! Models $y_i \sim \operatorname{Beta}(\mu_i \phi, (1 - \mu_i) \phi)$ with mean link
//! $g(\mu_i) = x_i^\top \beta$ (`Logit`, `Probit`, or `Cloglog`) and log-precision
//! parameterization $\phi = \exp(\gamma) > 0$. Estimated via exact analytic-gradient
//! BFGS followed by Fisher scoring refinement, with exact expected Fisher information
//! standard errors, log-likelihood, AIC/BIC, and Ferrari–Cribari-Neto pseudo-$R^2$
//! (matching `statsmodels.othermod.betareg.BetaModel` and R `betareg::betareg`).

use serde::{Deserialize, Serialize};
use so_core::{ConfInt, SoError, SoResult, SummaryTable};
use so_linalg::{
    ColPivQrSolver, Mat, MatRef, col_ref_from_slice, col_to_vec, gram_xtwx, inf_norm, mat_vec_mul,
    mat_vec_mul_into, validate_finite_mat,
};
use so_optim::{DiffObjective, OptimConfig, ScalarObjective, minimize_bfgs};
use so_special::{NeumaierSum, digamma, expit, lgamma, logit, norm_cdf, norm_ppf, trigamma};

use crate::utils::{
    CoefTableInput, build_summary_table, invert_symmetric_matrix, norm_pdf, normal_inference,
    resolve_col_names, serde_mat, std_errors_from_vcov, symmetrize, validate_xy,
};

/// Mean link function $g: (0, 1) \to \mathbb{R}$ for [`BetaRegModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BetaLink {
    /// Canonical logit link $g(\mu) = \ln(\mu / (1 - \mu))$.
    #[default]
    Logit,
    /// Probit link $g(\mu) = \Phi^{-1}(\mu)$.
    Probit,
    /// Complementary log-log link $g(\mu) = \ln(-\ln(1 - \mu))$.
    Cloglog,
}

impl BetaLink {
    /// Forward link $\eta = g(\mu)$ for $\mu \in (0, 1)$.
    #[inline]
    fn link(self, mu: f64) -> f64 {
        let m = mu.clamp(1e-12, 1.0 - 1e-12);
        match self {
            Self::Logit => logit(m),
            Self::Probit => norm_ppf(m),
            Self::Cloglog => (-(-m).ln_1p()).ln(),
        }
    }

    /// Inverse link $\mu = g^{-1}(\eta) \in (0, 1)$ and derivative $d\mu / d\eta > 0$.
    #[inline]
    fn inv_and_deriv(self, eta: f64) -> (f64, f64) {
        match self {
            Self::Logit => {
                let mu = expit(eta).clamp(1e-15, 1.0 - 1e-15);
                let dmu = (mu * (1.0 - mu)).max(1e-30);
                (mu, dmu)
            }
            Self::Probit => {
                let mu = norm_cdf(eta).clamp(1e-15, 1.0 - 1e-15);
                let dmu = norm_pdf(eta).max(1e-30);
                (mu, dmu)
            }
            Self::Cloglog => {
                let eta_c = eta.clamp(-35.0, 3.6);
                let exp_eta = eta_c.exp();
                let one_minus_mu = (-exp_eta).exp();
                let mu = (-(-exp_eta).exp_m1()).clamp(1e-15, 1.0 - 1e-15);
                let dmu = (one_minus_mu * exp_eta).max(1e-30);
                (mu, dmu)
            }
        }
    }
}

/// Configuration for [`BetaRegModel::fit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BetaRegConfig {
    /// Mean link function (default [`BetaLink::Logit`]).
    pub link: BetaLink,
    /// Maximum optimizer iterations (default `300`).
    pub max_iter: usize,
    /// Gradient infinity-norm convergence tolerance (default `1e-8`).
    pub tol: f64,
    /// Significance level $\alpha \in (0, 1)$ for confidence intervals (default `0.05`).
    pub alpha: f64,
}

impl Default for BetaRegConfig {
    fn default() -> Self {
        Self {
            link: BetaLink::Logit,
            max_iter: 300,
            tol: 1e-8,
            alpha: 0.05,
        }
    }
}

impl BetaRegConfig {
    /// Create a default configuration with the specified [`BetaLink`].
    #[must_use]
    pub fn with_link(mut self, link: BetaLink) -> Self {
        self.link = link;
        self
    }

    fn validate(&self) -> SoResult<()> {
        if self.max_iter == 0 {
            return Err(SoError::InvalidInput(
                "BetaRegConfig::max_iter must be >= 1".to_owned(),
            ));
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(SoError::InvalidInput(format!(
                "BetaRegConfig::tol must be finite and positive, got {}",
                self.tol
            )));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err(SoError::InvalidInput(format!(
                "BetaRegConfig::alpha must lie in (0, 1), got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// Fitted Beta regression result returned by [`BetaRegModel::fit`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BetaRegFit {
    /// Estimated mean submodel coefficients $\hat{\beta} \in \mathbb{R}^p$.
    pub coefficients: Vec<f64>,
    /// Estimated precision parameter $\hat{\phi} = \exp(\hat{\gamma}) > 0$.
    pub phi: f64,
    /// Estimated log-precision parameter $\hat{\gamma} = \ln \hat{\phi}$.
    pub log_phi: f64,
    /// Standard error of $\hat{\beta}$ from the expected Fisher information matrix.
    pub std_errors: Vec<f64>,
    /// Delta-method standard error of $\hat{\phi}$ ($\hat{\phi} \cdot \mathrm{SE}(\hat{\gamma})$).
    pub phi_se: f64,
    /// Asymptotic standard error of $\hat{\gamma} = \ln \hat{\phi}$.
    pub log_phi_se: f64,
    /// Wald $z$-statistics for $\hat{\beta}$.
    pub z_values: Vec<f64>,
    /// Two-sided $p$-values for $\hat{\beta}$.
    pub p_values: Vec<f64>,
    /// Asymptotic $(1 - \alpha)$ confidence intervals for $\hat{\beta}$.
    pub conf_int: Vec<ConfInt>,
    /// Full $(p + 1) \times (p + 1)$ inverse Fisher information matrix for $(\hat{\beta}, \hat{\gamma})$.
    #[serde(with = "serde_mat")]
    pub vcov: Mat<f64>,
    /// In-sample fitted means $\hat{\mu}_i = g^{-1}(x_i^\top \hat{\beta}) \in (0, 1)$.
    pub fitted: Vec<f64>,
    /// Raw residuals $y_i - \hat{\mu}_i$.
    pub residuals: Vec<f64>,
    /// Standardized Pearson residuals $(y_i - \hat{\mu}_i) / \sqrt{\hat{\mu}_i(1-\hat{\mu}_i)/(1+\hat{\phi})}$.
    pub pearson_residuals: Vec<f64>,
    /// Maximized Beta log-likelihood $\ell(\hat{\beta}, \hat{\gamma})$.
    pub log_likelihood: f64,
    /// Akaike Information Criterion $\mathrm{AIC} = -2\ell + 2(p + 1)$.
    pub aic: f64,
    /// Bayesian Information Criterion $\mathrm{BIC} = -2\ell + (p + 1)\ln n$.
    pub bic: f64,
    /// Ferrari & Cribari-Neto (2004) pseudo-$R^2$: squared correlation $\operatorname{Corr}(g(y), \hat{\eta})^2$.
    pub pseudo_r2: f64,
    /// Mean link function used during estimation.
    pub link: BetaLink,
    /// Number of observations $n$.
    pub n_obs: usize,
    /// Predictor column names.
    pub col_names: Vec<String>,
    /// Optimizer iterations executed.
    pub iterations: usize,
    /// Whether the MLE converged within `tol`.
    pub converged: bool,
}

impl BetaRegFit {
    /// Predict conditional mean responses $\hat{\mu}_{\text{new}} = g^{-1}(X_{\text{new}} \hat{\beta}) \in (0, 1)$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::DimensionMismatch`] or [`SoError::NonFiniteInput`] if `x_new` is invalid.
    pub fn predict_mean(&self, x_new: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        let p = self.coefficients.len();
        if x_new.ncols() != p {
            return Err(SoError::DimensionMismatch {
                context: "BetaRegFit::predict_mean columns".to_owned(),
                expected: p,
                actual: x_new.ncols(),
            });
        }
        validate_finite_mat("x_new", x_new)?;
        let eta = mat_vec_mul(x_new, &self.coefficients)?;
        Ok(eta
            .into_iter()
            .map(|e| self.link.inv_and_deriv(e).0)
            .collect())
    }

    /// Construct a formatted, serializable [`SummaryTable`] of Beta regression estimates.
    #[must_use]
    pub fn summary(&self) -> SummaryTable {
        let metadata = vec![
            ("Observations".to_owned(), format!("{}", self.n_obs)),
            ("Link".to_owned(), format!("{:?}", self.link)),
            (
                "Precision (phi)".to_owned(),
                format!("{:.4} (SE {:.4})", self.phi, self.phi_se),
            ),
            (
                "Log-Likelihood".to_owned(),
                format!("{:.4}", self.log_likelihood),
            ),
            ("AIC".to_owned(), format!("{:.4}", self.aic)),
            ("BIC".to_owned(), format!("{:.4}", self.bic)),
            (
                "Pseudo R-squared".to_owned(),
                format!("{:.4}", self.pseudo_r2),
            ),
            ("Converged".to_owned(), format!("{}", self.converged)),
        ];
        let coefs = CoefTableInput {
            names: &self.col_names,
            estimates: &self.coefficients,
            std_errors: &self.std_errors,
            statistics: &self.z_values,
            p_values: &self.p_values,
            conf_int: &self.conf_int,
        };
        let notes = vec![format!(
            "Precision log(phi) = {:.4} (SE {:.4}); expected Fisher information covariance.",
            self.log_phi, self.log_phi_se
        )];
        build_summary_table("Beta Regression Results", metadata, &coefs, notes)
    }
}

/// Negative Beta log-likelihood objective with exact analytic gradient for BFGS.
struct BetaNegLogLik<'a> {
    x: MatRef<'a, f64>,
    log_y: Vec<f64>,
    log_1my: Vec<f64>,
    ystar: Vec<f64>,
    link: BetaLink,
}

impl<'a> BetaNegLogLik<'a> {
    fn new(x: MatRef<'a, f64>, y: &[f64], link: BetaLink) -> Self {
        let log_y: Vec<f64> = y.iter().map(|&yi| yi.ln()).collect();
        let log_1my: Vec<f64> = y.iter().map(|&yi| (-yi).ln_1p()).collect();
        let ystar: Vec<f64> = log_y
            .iter()
            .zip(log_1my.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Self {
            x,
            log_y,
            log_1my,
            ystar,
            link,
        }
    }

    /// Evaluate the exact expected Fisher information matrix $K(\beta, \gamma) \in \mathbb{R}^{(p+1)\times(p+1)}$
    /// and analytic score vector $U(\beta, \gamma) \in \mathbb{R}^{p+1}$.
    fn score_and_fisher(&self, theta: &[f64]) -> SoResult<(f64, Vec<f64>, Mat<f64>)> {
        let n = self.x.nrows();
        let p = self.x.ncols();
        let beta = &theta[..p];
        let gamma = theta[p].clamp(-20.0, 20.0);
        let phi = gamma.exp();
        let lg_phi = lgamma(phi);
        let dg_phi = digamma(phi);
        let tg_phi = trigamma(phi);

        let eta = mat_vec_mul(self.x, beta)?;
        let mut ll = NeumaierSum::new();
        let mut score = vec![0.0_f64; p + 1];
        let mut sf1_vec = Vec::with_capacity(n);
        let mut w_bb_vec = Vec::with_capacity(n);
        let mut w_bg_vec = Vec::with_capacity(n);
        let mut fisher_pp = 0.0_f64;

        for i in 0..n {
            let (mu, t) = self.link.inv_and_deriv(eta[i]);
            let a = (mu * phi).max(1e-12);
            let b = ((1.0 - mu) * phi).max(1e-12);

            ll.add(
                lg_phi - lgamma(a) - lgamma(b)
                    + (a - 1.0) * self.log_y[i]
                    + (b - 1.0) * self.log_1my[i],
            );

            let dg_a = digamma(a);
            let dg_b = digamma(b);
            let ymu_star = self.ystar[i] - (dg_a - dg_b);

            let sf1 = phi * t * ymu_star;
            let sf2 = phi * (mu * ymu_star + self.log_1my[i] - (dg_b - dg_phi));
            score[p] += sf2;
            sf1_vec.push(sf1);

            let tg_a = trigamma(a);
            let tg_b = trigamma(b);
            let var_star = tg_a + tg_b;
            let c = -tg_b;
            let var_t = tg_b - tg_phi;

            let w_bb = (phi * t) * (phi * t) * var_star;
            let w_bg = phi * phi * t * (mu * var_star + c);
            let w_gg = phi * phi * (mu * mu * var_star + 2.0 * mu * c + var_t);

            w_bb_vec.push(w_bb);
            w_bg_vec.push(w_bg);
            fisher_pp += w_gg;
        }

        mat_vec_mul_into(self.x.transpose(), &sf1_vec, &mut score[..p])?;
        let f_bb = gram_xtwx(self.x, &w_bb_vec)?;
        let f_bg = mat_vec_mul(self.x.transpose(), &w_bg_vec)?;

        let mut fisher = Mat::<f64>::zeros(p + 1, p + 1);
        for l in 0..p {
            for j in 0..p {
                fisher[(j, l)] = f_bb[(j, l)];
            }
            fisher[(l, p)] = f_bg[l];
            fisher[(p, l)] = f_bg[l];
        }
        fisher[(p, p)] = fisher_pp;
        symmetrize(&mut fisher)?;
        Ok((ll.sum(), score, fisher))
    }
}

impl ScalarObjective for BetaNegLogLik<'_> {
    fn value(&self, theta: &[f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        if theta.len() != p + 1 {
            return Err(SoError::DimensionMismatch {
                context: "BetaNegLogLik::value".to_owned(),
                expected: p + 1,
                actual: theta.len(),
            });
        }
        let beta = &theta[..p];
        let gamma = theta[p];
        if !gamma.is_finite() || gamma.abs() > 25.0 {
            return Ok(1e300);
        }
        let phi = gamma.exp();
        let lg_phi = lgamma(phi);
        let eta = mat_vec_mul(self.x, beta)?;
        let mut ll = NeumaierSum::new();
        for i in 0..self.x.nrows() {
            let (mu, _) = self.link.inv_and_deriv(eta[i]);
            let a = (mu * phi).max(1e-12);
            let b = ((1.0 - mu) * phi).max(1e-12);
            ll.add(
                lg_phi - lgamma(a) - lgamma(b)
                    + (a - 1.0) * self.log_y[i]
                    + (b - 1.0) * self.log_1my[i],
            );
        }
        let val = -ll.sum();
        if val.is_finite() { Ok(val) } else { Ok(1e300) }
    }
}

impl DiffObjective for BetaNegLogLik<'_> {
    fn value_and_grad(&self, theta: &[f64], grad: &mut [f64]) -> SoResult<f64> {
        let p = self.x.ncols();
        if theta.len() != p + 1 || grad.len() != p + 1 {
            return Err(SoError::DimensionMismatch {
                context: "BetaNegLogLik::value_and_grad".to_owned(),
                expected: p + 1,
                actual: theta.len().min(grad.len()),
            });
        }
        let beta = &theta[..p];
        let gamma = theta[p];
        if !gamma.is_finite() || gamma.abs() > 25.0 {
            for g in grad.iter_mut() {
                *g = 0.0;
            }
            return Ok(1e300);
        }

        let phi = gamma.exp();
        let lg_phi = lgamma(phi);
        let dg_phi = digamma(phi);
        let eta = mat_vec_mul(self.x, beta)?;

        let mut ll = NeumaierSum::new();
        grad.fill(0.0);
        let mut grad_gamma = NeumaierSum::new();
        let mut neg_sf1 = Vec::with_capacity(self.x.nrows());

        for i in 0..self.x.nrows() {
            let (mu, t) = self.link.inv_and_deriv(eta[i]);
            let a = (mu * phi).max(1e-12);
            let b = ((1.0 - mu) * phi).max(1e-12);

            ll.add(
                lg_phi - lgamma(a) - lgamma(b)
                    + (a - 1.0) * self.log_y[i]
                    + (b - 1.0) * self.log_1my[i],
            );

            let dg_a = digamma(a);
            let dg_b = digamma(b);
            let ymu_star = self.ystar[i] - (dg_a - dg_b);
            let sf1 = phi * t * ymu_star;
            let sf2 = phi * (mu * ymu_star + self.log_1my[i] - (dg_b - dg_phi));

            neg_sf1.push(-sf1);
            grad_gamma.add(-sf2);
        }
        if mat_vec_mul_into(self.x.transpose(), &neg_sf1, &mut grad[..p]).is_err() {
            grad.fill(0.0);
            return Ok(1e300);
        }
        grad[p] = grad_gamma.sum();

        let val = -ll.sum();
        if val.is_finite() && grad.iter().all(|v| v.is_finite()) {
            Ok(val)
        } else {
            Ok(1e300)
        }
    }
}

/// Ferrari & Cribari-Neto (2004) Beta regression estimator for responses $y \in (0, 1)$.
#[derive(Debug, Clone, Copy, Default)]
pub struct BetaRegModel;

impl BetaRegModel {
    /// Fit a Beta regression model on design matrix `x` ($n \times p$) and continuous
    /// proportion response `y` strictly in `(0, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid configuration, dimension mismatch, non-finite inputs,
    /// any $y_i \notin (0, 1)$, insufficient observations ($n \le p + 1$), or optimization failure.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        config: &BetaRegConfig,
        col_names: Option<&[String]>,
    ) -> SoResult<BetaRegFit> {
        config.validate()?;
        let (n, p) = validate_xy("BetaRegModel::fit", x, y)?;
        if crate::utils::factor_equilibrated_qr_mat(x, n)?.0.rank() < p {
            return Err(SoError::SingularMatrix(
                "BetaRegModel::fit: design matrix is rank-deficient".to_owned(),
            ));
        }
        if n <= p + 1 {
            return Err(SoError::InsufficientObservations {
                context: "BetaRegModel::fit".to_owned(),
                required: p + 2,
                actual: n,
            });
        }
        for (idx, &yi) in y.iter().enumerate() {
            if yi <= 0.0 || yi >= 1.0 {
                return Err(SoError::InvalidInput(format!(
                    "BetaRegModel::fit requires y strictly in (0, 1); y[{idx}] = {yi}"
                )));
            }
        }
        let names = resolve_col_names(p, col_names)?;

        // Ferrari & Cribari-Neto (2004) starting values: OLS on g(y), then delta-method phi_0.
        let g_y: Vec<f64> = y.iter().map(|&yi| config.link.link(yi)).collect();
        let qr = ColPivQrSolver::factor(x, None)?;
        let beta0 = col_to_vec(qr.solve_ls(col_ref_from_slice(&g_y))?.as_ref());
        let eta0 = mat_vec_mul(x, &beta0)?;
        let sse0: f64 = g_y
            .iter()
            .zip(eta0.iter())
            .map(|(&a, &b)| (a - b).powi(2))
            .sum();
        let sigma_e2 = (sse0 / ((n - p) as f64)).max(1e-6);

        let mut phi_sum = 0.0_f64;
        for &e0 in &eta0 {
            let (mu0, t0) = config.link.inv_and_deriv(e0);
            let var_y = sigma_e2 * t0 * t0;
            let phi_i = (mu0 * (1.0 - mu0) / var_y.max(1e-10) - 1.0).max(0.1);
            phi_sum += phi_i;
        }
        let phi0 = (phi_sum / (n as f64)).clamp(0.5, 500.0);

        let mut theta0 = Vec::with_capacity(p + 1);
        theta0.extend_from_slice(&beta0);
        theta0.push(phi0.ln());

        let obj = BetaNegLogLik::new(x, y, config.link);
        let opt_cfg = OptimConfig {
            max_iter: config.max_iter,
            grad_tol: config.tol,
            f_tol: 1e-13,
            x_tol: 1e-12,
        };
        let opt = minimize_bfgs(&obj, &theta0, &opt_cfg)?;

        let mut theta = opt.x;
        let mut iterations = opt.iterations;

        // Polish with damped Fisher scoring (up to 15 steps) for tightest MLE accuracy.
        let (mut ll, mut score, mut fisher) = obj.score_and_fisher(&theta)?;
        let mut grad_inf = inf_norm(&score);
        let mut converged = grad_inf <= config.tol * (n as f64).max(1.0);

        for _ in 0..15 {
            if grad_inf <= config.tol {
                converged = true;
                break;
            }
            let inv_k = match invert_symmetric_matrix(fisher.as_ref()) {
                Ok(inv) => inv,
                Err(_) => break,
            };
            let step = mat_vec_mul(inv_k.as_ref(), &score)?;
            if !step.iter().all(|v| v.is_finite()) {
                break;
            }
            let mut alpha_step = 1.0_f64;
            let mut accepted = false;
            let mut cand = vec![0.0_f64; p + 1];
            for _ in 0..12 {
                for j in 0..=p {
                    cand[j] = theta[j] + alpha_step * step[j];
                }
                cand[p] = cand[p].clamp(-20.0, 20.0);
                let cand_nll = obj.value(&cand)?;
                // Near a stationary point the improvement can be smaller than
                // rounding in lgamma(phi) - lgamma(a) - lgamma(b). Require a
                // decreasing analytic score when the likelihood rounds down.
                let roundoff =
                    16.0 * f64::EPSILON * (n as f64) * lgamma(theta[p].exp()).abs().max(1.0);
                if cand_nll.is_finite() && -cand_nll >= ll - roundoff {
                    let (new_ll, new_score, new_fisher) = obj.score_and_fisher(&cand)?;
                    let new_grad = inf_norm(&new_score);
                    if !new_score.iter().all(|v| v.is_finite())
                        || (new_ll < ll && new_grad >= grad_inf)
                    {
                        alpha_step *= 0.5;
                        continue;
                    }
                    theta.copy_from_slice(&cand);
                    ll = new_ll;
                    score = new_score;
                    fisher = new_fisher;
                    grad_inf = new_grad;
                    iterations += 1;
                    accepted = true;
                    break;
                }
                alpha_step *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        if grad_inf <= config.tol * (n as f64).sqrt().max(1.0) {
            converged = true;
        }
        if !converged {
            return Err(SoError::ConvergenceFailure {
                algorithm: "BetaReg MLE".to_owned(),
                iterations,
                detail: format!("BetaReg MLE failed to converge (grad_inf = {grad_inf:.3e})"),
            });
        }

        let vcov = invert_symmetric_matrix(fisher.as_ref())?;
        let all_se = std_errors_from_vcov(vcov.as_ref());
        let coefficients = theta[..p].to_vec();
        let std_errors = all_se[..p].to_vec();
        let log_phi = theta[p];
        let phi = log_phi.exp();
        let log_phi_se = all_se[p];
        let phi_se = phi * log_phi_se;

        let (z_values, p_values, conf_int) =
            normal_inference(&coefficients, &std_errors, config.alpha)?;

        let eta_hat = mat_vec_mul(x, &coefficients)?;
        let mut fitted = Vec::with_capacity(n);
        let mut residuals = Vec::with_capacity(n);
        let mut pearson_residuals = Vec::with_capacity(n);
        for (i, &ei) in eta_hat.iter().enumerate() {
            let (mu, _) = config.link.inv_and_deriv(ei);
            let res = y[i] - mu;
            let sd_y = (mu * (1.0 - mu) / (1.0 + phi)).max(1e-30).sqrt();
            fitted.push(mu);
            residuals.push(res);
            pearson_residuals.push(res / sd_y);
        }

        // Ferrari & Cribari-Neto (2004) pseudo-R^2 = Corr(g(y), eta_hat)^2.
        let nf = n as f64;
        let mean_gy = g_y.iter().sum::<f64>() / nf;
        let mean_eta = eta_hat.iter().sum::<f64>() / nf;
        let mut s_gg = 0.0_f64;
        let mut s_ee = 0.0_f64;
        let mut s_ge = 0.0_f64;
        for (&a, &b) in g_y.iter().zip(eta_hat.iter()) {
            let da = a - mean_gy;
            let db = b - mean_eta;
            s_gg += da * da;
            s_ee += db * db;
            s_ge += da * db;
        }
        let pseudo_r2 = if s_gg > 0.0 && s_ee > 0.0 {
            ((s_ge * s_ge) / (s_gg * s_ee)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let k_params = (p + 1) as f64;
        let aic = -2.0 * ll + 2.0 * k_params;
        let bic = -2.0 * ll + k_params * nf.ln();

        Ok(BetaRegFit {
            coefficients,
            phi,
            log_phi,
            std_errors,
            phi_se,
            log_phi_se,
            z_values,
            p_values,
            conf_int,
            vcov,
            fitted,
            residuals,
            pearson_residuals,
            log_likelihood: ll,
            aic,
            bic,
            pseudo_r2,
            link: config.link,
            n_obs: n,
            col_names: names,
            iterations,
            converged,
        })
    }
}
