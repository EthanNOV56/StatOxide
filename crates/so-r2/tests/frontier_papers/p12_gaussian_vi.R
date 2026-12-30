# =============================================================================
# Paper 12: Full-Covariance Gaussian Variational Inference (Bayesian / VI)
# Citation: Katsevich, A., & Rigollet, P. (2024). "On the Approximation
#           Accuracy of Gaussian Variational Inference."
#           The Annals of Statistics, 52(4), 1384-1409.
# Provenance: Tier B (Clean-Room implementation of full-covariance Gaussian VI
#             vs Laplace approximation on Bayesian logistic posteriors written
#             strictly from Section 2 equations; zero GPL source code).
# Primary Constructs: lower-triangular Cholesky reparameterization inside
#                     nlminb (ReverseGraph + softplus hardening), companion
#                     Laplace MAP via optim(BFGS, hessian=TRUE) (HyperDual).
# =============================================================================

gaussian_vi_logistic <- function(X, y, Z_qmc, prior_sd) {
  d <- ncol(X)
  S_draws <- nrow(Z_qmc)
  inv_prior_var <- 1.0 / (prior_sd^2)
  n_tril <- (d * (d + 1L)) / 2L
  n_var_par <- d + n_tril

  # Part 1: Companion Laplace approximation N(theta_MAP, H_MAP^{-1})
  # via optim(BFGS, hessian=TRUE) -> ReverseGraph / HyperDual exact MAP Hessian!
  neg_log_post <- function(theta) {
    eta <- as.vector(X %*% theta)
    # log(1 + exp(eta)) triggers automatic softplus numerical hardening!
    sum(log(1.0 + exp(eta)) - y * eta) + 0.5 * inv_prior_var * sum(theta^2)
  }
  fit_map <- optim(
    par = rep(0.0, d),
    fn = neg_log_post,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-12, maxit = 500L)
  )
  laplace_mean <- fit_map$par
  laplace_hess <- fit_map$hessian
  laplace_cov <- solve(laplace_hess)

  # Initialize VI parameters at Laplace approximation (mu = theta_MAP, L = chol(cov)').
  U_lap <- chol(0.5 * (laplace_cov + t(laplace_cov)) + 1e-10 * diag(d))
  L_lap <- t(U_lap)
  init_vi <- numeric(n_var_par)
  for (j in seq_len(d)) {
    init_vi[j] <- laplace_mean[j]
  }
  idx_p <- d + 1L
  for (i in seq_len(d)) {
    for (j in seq_len(i)) {
      if (i == j) {
        init_vi[idx_p] <- log(max(L_lap[i, j], 1e-6))
      } else {
        init_vi[idx_p] <- L_lap[i, j]
      }
      idx_p <- idx_p + 1L
    }
  }

  # Part 2: Full-Covariance Gaussian VI minimizing negative ELBO via nlminb:
  #   -ELBO(mu, L) = (1/S) * sum_{s=1}^S V(mu + L z_s) - sum_{j=1}^d log L_{jj} - 0.5*d*(1 + log(2*pi))
  entropy_const <- 0.5 * d * (1.0 + log(2.0 * pi))
  neg_elbo <- function(vpar) {
    # Accumulate log-determinant of lower-triangular Cholesky factor L.
    log_det_l <- 0.0
    pos_d <- d + 1L
    for (i in seq_len(d)) {
      for (j in seq_len(i)) {
        if (i == j) {
          log_det_l <- log_det_l + vpar[pos_d]
        }
        pos_d <- pos_d + 1L
      }
    }

    # Evaluate average reparameterized potential V(mu + L z_s) across S fixed QMC draws.
    pot_sum <- 0.0
    for (s in seq_len(S_draws)) {
      theta_s <- numeric(d)
      pos_s <- d + 1L
      for (i in seq_len(d)) {
        acc <- vpar[i]
        for (j in seq_len(i)) {
          l_ij <- if (i == j) exp(vpar[pos_s]) else vpar[pos_s]
          acc <- acc + l_ij * Z_qmc[s, j]
          pos_s <- pos_s + 1L
        }
        theta_s[i] <- acc
      }
      eta_s <- as.vector(X %*% theta_s)
      v_s <- sum(log(1.0 + exp(eta_s)) - y * eta_s) + 0.5 * inv_prior_var * sum(theta_s^2)
      pot_sum <- pot_sum + v_s
    }

    pot_sum / S_draws - log_det_l - entropy_const
  }

  fit_vi <- nlminb(start = init_vi, objective = neg_elbo)
  v_hat <- fit_vi$par
  vi_mean <- v_hat[1L:d]
  elbo_hat <- -fit_vi$objective

  # Reconstruct lower-triangular L_hat and posterior covariance Sigma_VI = L_hat L_hat'.
  L_hat <- matrix(0.0, d, d)
  pos_out <- d + 1L
  for (i in seq_len(d)) {
    for (j in seq_len(i)) {
      if (i == j) {
        L_hat[i, j] <- exp(v_hat[pos_out])
      } else {
        L_hat[i, j] <- v_hat[pos_out]
      }
      pos_out <- pos_out + 1L
    }
  }
  vi_cov <- tcrossprod(L_hat)
  mean_l2_gap <- sqrt(sum((vi_mean - laplace_mean)^2))

  list(
    vi_mean = vi_mean,
    vi_cov = vi_cov,
    elbo = elbo_hat,
    laplace_mean = laplace_mean,
    laplace_cov = laplace_cov,
    mean_l2_gap = mean_l2_gap,
    converged = fit_vi$convergence == 0L
  )
}
