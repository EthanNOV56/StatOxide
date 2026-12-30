# =============================================================================
# Paper 11: Adaptive Huber Regression (Robust M-Estimation)
# Citation: Sun, Q., Zhou, W.-X., & Fan, J. (2020). "Adaptive Huber
#           Regression." Journal of the American Statistical Association,
#           115(529), 254-265.
# Provenance: Tier B (Clean-Room implementation written strictly from published
#             Section 2-3 equations; zero GPL source code copied from CRAN
#             `adaHuber`).
# Primary Constructs: piecewise-smooth ifelse Huber loss inside optim(BFGS) ->
#                     automatic ForwardDual AD, uniroot for tuning-free tau
#                     calibration, sandwich M-estimator SE & AutoInfer contribs.
# =============================================================================

adaptive_huber_fit <- function(X, y) {
  n <- nrow(X)
  p <- ncol(X)
  # Tuning-free calibration target rhs = (p + log(n)) / n (Sun-Zhou-Fan Eq. 2.4).
  rhs_target <- (p * 1.0 + log(n * 1.0)) / (n * 1.0)
  if (rhs_target >= 0.85) {
    rhs_target <- 0.5
  }

  # Initialize beta at OLS solution.
  beta <- qr.solve(X, y)
  tau <- 1.345 * sd(y - as.vector(X %*% beta))

  # Alternating empirical calibration of tau (uniroot) and Huber M-estimation (ForwardDual).
  for (iter in seq_len(6L)) {
    r_cur <- y - as.vector(X %*% beta)
    r2 <- r_cur^2
    r_max <- max(abs(r_cur))

    # Fixed-point equation: mean(min(r_i^2, tau^2) / tau^2) = rhs_target.
    tau_eq <- function(t_val) {
      t2 <- t_val^2
      mean(pmin(r2, t2) / t2) - rhs_target
    }
    lo_t <- max(1e-4 * r_max, 1e-6)
    hi_t <- max(r_max * 10.0, 10.0)
    f_lo <- mean(pmin(r2, lo_t^2) / (lo_t^2)) - rhs_target
    f_hi <- mean(pmin(r2, hi_t^2) / (hi_t^2)) - rhs_target
    if (f_lo > 0.0 && f_hi < 0.0) {
      rt <- uniroot(tau_eq, lower = lo_t, upper = hi_t, tol = 1e-11)
      tau <- rt$root
    }

    tau_fixed <- tau
    huber_obj <- function(b) {
      res <- y - as.vector(X %*% b)
      ar <- abs(res)
      # Parameter-dependent piecewise ifelse -> automatic ForwardDual AD!
      loss <- ifelse(ar <= tau_fixed, 0.5 * res^2, tau_fixed * (ar - 0.5 * tau_fixed))
      mean(loss)
    }
    fit_b <- optim(
      par = beta,
      fn = huber_obj,
      method = "BFGS",
      control = list(reltol = 1e-12, maxit = 500L)
    )
    beta <- fit_b$par
  }

  # Exact Huber M-estimator sandwich covariance & signed influence contributions.
  resid <- y - as.vector(X %*% beta)
  ar_final <- abs(resid)
  psi_r <- ifelse(ar_final <= tau, resid, tau * sign(resid))
  psi_prime <- ifelse(ar_final <= tau, 1.0, 0.0)

  # Bread = X' diag(psi_prime) X, Meat = X' diag(psi^2) X.
  bread <- crossprod(X, sweep(X, 1, psi_prime, "*"))
  bread_inv <- solve(bread + 1e-10 * diag(p))
  scores <- sweep(X, 1, psi_r, "*")
  contributions <- scores %*% bread_inv
  vcov_sand <- crossprod(contributions)
  se <- sqrt(pmax(diag(vcov_sand), 0.0))

  list(
    coef = beta,
    tau = tau,
    se = se,
    resid_mad = mad(resid),
    contributions = contributions
  )
}
