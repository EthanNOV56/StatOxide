# =============================================================================
# Paper 10: Maximum Likelihood Estimation for Score-Driven (GAS) Volatility
# Citation: Blasques, F., van Brummelen, J., Koopman, S. J., & Lucas, A.
#           (2022). "Maximum Likelihood Estimation for Score-Driven Models."
#           Journal of Econometrics, 227(2), 325-346.
# Provenance: Tier B (Clean-Room implementation of Student-t GAS(1,1) log-scale
#             MLE written strictly from published paper equations; zero GPL
#             source code copied from CRAN `GAS`).
# Primary Constructs: tight sequential `for (t in 2L:T_len)` nonlinear state
#                     recursion inside optim(BFGS, hessian=TRUE) -> ReverseGraph
#                     + HyperDual observed Fisher Hessian, lgamma, ln_1p &
#                     expit automatic numerical hardening.
# =============================================================================

gas_t_mle <- function(y) {
  T_len <- length(y)
  y2 <- y^2

  # Unconstrained parameter vector par = c(omega, a_raw, b_raw, eta_raw):
  #   A  = 0.25 * tanh(a_raw)                     in (-0.25, 0.25)
  #   B  = 0.98 * (1 / (1 + exp(-b_raw)))         in (0, 0.98)  [expit hardening!]
  #   nu = 2.5 + exp(eta_raw)                     in (2.5, +inf)
  nll_gas <- function(par) {
    omega <- par[1L]
    a_coef <- 0.25 * tanh(par[2L])
    b_coef <- 0.98 * (1.0 / (1.0 + exp(-par[3L])))
    nu <- 2.5 + exp(par[4L])
    nm2 <- nu - 2.0

    # Constant Student-t log-density normalizing term.
    c_t <- lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu) - 0.5 * log(nm2 * pi)

    # Initialize log-scale at unconditional mean f_1 = omega / (1 - B).
    f_t <- omega / (1.0 - b_coef)
    nll <- 0.0

    for (t in seq_len(T_len)) {
      yt2 <- y2[t]
      ef <- exp(f_t)
      denom <- nm2 * ef + yt2
      # Student-t log-likelihood contribution; log(1 + ...) triggers ln_1p hardening!
      ll_t <- c_t - 0.5 * f_t - 0.5 * (nu + 1.0) * log(1.0 + yt2 / (nm2 * ef))
      nll <- nll - ll_t
      # Scaled conditional score recursion (Creal-Koopman-Lucas / Blasques et al. Eq. 2):
      s_t <- 0.5 * ((nu + 1.0) * yt2 / denom - 1.0)
      f_t <- omega + a_coef * s_t + b_coef * f_t
    }

    # Tiny smooth boundary stabilizer ensuring strict interiority on short samples.
    nll + 1e-6 * sum(par^2)
  }

  init_par <- c(0.0, 0.3, 1.5, 1.5)
  fit <- optim(
    par = init_par,
    fn = nll_gas,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-5, 4L))
  )
  p_hat <- fit$par

  omega_hat <- p_hat[1L]
  a_hat <- 0.25 * tanh(p_hat[2L])
  b_hat <- 0.98 * (1.0 / (1.0 + exp(-p_hat[3L])))
  nu_hat <- 2.5 + exp(p_hat[4L])

  # Reconstruct filtered log-volatility path f_t at MLE.
  f_path <- numeric(T_len)
  f_cur <- omega_hat / (1.0 - b_hat)
  nm2_hat <- nu_hat - 2.0
  for (t in seq_len(T_len)) {
    f_path[t] <- f_cur
    yt2 <- y2[t]
    ef <- exp(f_cur)
    s_t <- 0.5 * ((nu_hat + 1.0) * yt2 / (nm2_hat * ef + yt2) - 1.0)
    f_cur <- omega_hat + a_hat * s_t + b_hat * f_cur
  }

  # Observed Fisher information covariance from exact HyperDual Hessian.
  hess_obs <- fit$hessian
  vcov_raw <- solve(hess_obs + 1e-8 * diag(4L))
  se_raw <- sqrt(pmax(diag(vcov_raw), 0.0))

  list(
    par_raw = p_hat,
    omega = omega_hat,
    alpha_score = a_hat,
    beta_ar = b_hat,
    df_nu = nu_hat,
    neg_loglik = fit$value,
    se_raw = se_raw,
    hessian = hess_obs,
    f_final = f_path[T_len],
    converged = fit$convergence == 0L
  )
}
