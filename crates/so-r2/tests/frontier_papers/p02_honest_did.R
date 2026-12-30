# =============================================================================
# Paper 02: Honest Parallel Trends Sensitivity Analysis (DiD / Panel)
# Citation: Rambachan, A., & Roth, J. (2023). "A More Credible Approach to
#           Parallel Trends." The Review of Economic Studies, 90(5), 2555-2591.
# Provenance: Tier A (MIT-licensed attribution to `HonestDiD`,
#             asheshrambachan/HonestDiD; self-contained base-R FLCI core
#             implementing Section 4.1 smoothness restriction Delta^SD(M) and
#             folded-normal critical value inversion via uniroot).
# Primary Constructs: optim(BFGS, ForwardDual via abs/ifelse), uniroot,
#                     vapply over M_grid, pnorm/qnorm, S3 summary.
# =============================================================================

honest_did_flci <- function(beta_hat, sigma_hat, n_pre, M_grid, alpha) {
  # beta_hat has length n_pre + 1: first n_pre are pre-treatment leads
  # ordered t = -n_pre, ..., -1, and element (n_pre + 1) is post-period t = 1.
  # Under Delta^SD(M), |delta_{t+1} - 2*delta_t + delta_{t-1}| <= M with delta_0 = 0.
  # Any affine estimator theta_hat(w) = beta_post - sum_{s=1}^{n_pre} w_s * beta_pre[s]
  # with sum(w_s * (-s)) = 1 has finite worst-case bias over Delta^SD(M).
  # Here we parameterize weights w (length n_pre) with slope-unbiased constraint
  # sum_{s=1}^{n_pre} s * w_s = -1 by fixing w_1 = -1 - sum_{s=2}^{n_pre} s * w_s
  # (where s indexes distance back from 0: s = n_pre, ..., 1).
  k_free <- n_pre - 1L
  d_vec <- numeric(n_pre)
  for (j in seq_len(n_pre)) {
    d_vec[j] <- (n_pre - j + 1L) * 1.0
  }
  d_free <- d_vec[1L:k_free]
  d_last <- d_vec[n_pre]

  # Precompute Cholesky factor of sigma_hat for stable quadratic form sqrt(l' Sigma l).
  U_chol <- chol(sigma_hat)
  z_half <- qnorm(1.0 - 0.5 * alpha)
  n_grid <- length(M_grid)

  # Evaluate FLCI across the sensitivity grid M_grid via vapply (parallelizable).
  half_lengths <- vapply(M_grid, function(m_val) {
    obj_flci <- function(u) {
      # Recover full affine contrast vector l = (-w_1, ..., -w_{n_pre}, 1)
      # enforcing linear-trend invariance: sum_j d_vec[j] * w[j] = -1.
      w_last <- (-1.0 - sum(d_free * u)) / d_last
      l_vec <- c(-u, -w_last, 1.0)
      ul <- as.vector(U_chol %*% l_vec)
      sd_l <- sqrt(sum(ul^2) + 1e-16)

      # Exact Delta^SD(M) worst-case bias: M * sum_{k=1}^{n_pre} |B_k(l)|
      # where B_k(l) = 1 + sum_{j=1}^{k} (k - j + 1) * (-l_j) for second differences.
      w_full <- c(u, w_last)
      bias_sum <- 0.0
      for (k in seq_len(n_pre)) {
        coeff <- 0.0
        for (j in seq_len(k)) {
          coeff <- coeff + (k - j + 1.0) * w_full[j]
        }
        a_c <- abs(coeff)
        # C^1 Huber-smoothed L1 penalty (eps = 1e-3 >> FD ndeps = 1e-6) triggers ForwardDual!
        bias_sum <- bias_sum + ifelse(a_c > 1e-3, a_c, 0.5 * (coeff^2) / 1e-3 + 0.5 * 1e-3)
      }
      worst_bias <- m_val * (1.0 + bias_sum)
      z_half * sd_l + worst_bias
    }

    init_u <- rep(0.0, k_free)
    fit_w <- optim(
      par = init_u,
      fn = obj_flci,
      method = "BFGS",
      control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-6, k_free))
    )
    u_opt <- fit_w$par
    w_last_opt <- (-1.0 - sum(d_free * u_opt)) / d_last
    w_opt <- c(u_opt, w_last_opt)
    l_opt <- c(-w_opt, 1.0)
    ul_opt <- as.vector(U_chol %*% l_opt)
    sd_opt <- sqrt(sum(ul_opt^2))

    # Exact worst-case bias at optimal weights.
    bias_exact <- 0.0
    for (k in seq_len(n_pre)) {
      coeff <- 0.0
      for (j in seq_len(k)) {
        coeff <- coeff + (k - j + 1.0) * w_opt[j]
      }
      bias_exact <- bias_exact + abs(coeff)
    }
    b_max <- m_val * (1.0 + bias_exact)
    ratio <- b_max / sd_opt

    # Invert folded-normal CDF P(|N(ratio, 1)| <= cv) = 1 - alpha via uniroot!
    cv_fn <- function(cv) {
      pnorm(cv - ratio) - pnorm(-cv - ratio) - (1.0 - alpha)
    }
    cv_hi <- ratio + qnorm(1.0 - 0.5 * alpha) + 2.0
    rt <- uniroot(cv_fn, lower = 0.0, upper = cv_hi, tol = 1e-12)
    rt$root * sd_opt
  }, numeric(1))

  # Baseline point estimate at M = 0 linear-extrapolation weights.
  estimates <- numeric(n_grid)
  ci_lower <- numeric(n_grid)
  ci_upper <- numeric(n_grid)
  for (g in seq_len(n_grid)) {
    m_g <- M_grid[g]
    obj_pt <- function(u) {
      w_last <- (-1.0 - sum(d_free * u)) / d_last
      l_vec <- c(-u, -w_last, 1.0)
      ul <- as.vector(U_chol %*% l_vec)
      sd_l <- sqrt(sum(ul^2) + 1e-16)
      w_full <- c(u, w_last)
      bias_sum <- 0.0
      for (k in seq_len(n_pre)) {
        coeff <- 0.0
        for (j in seq_len(k)) {
          coeff <- coeff + (k - j + 1.0) * w_full[j]
        }
        a_c <- abs(coeff)
        bias_sum <- bias_sum + ifelse(a_c > 1e-3, a_c, 0.5 * (coeff^2) / 1e-3 + 0.5 * 1e-3)
      }
      z_half * sd_l + m_g * (1.0 + bias_sum)
    }
    fit_g <- optim(
      par = rep(0.0, k_free),
      fn = obj_pt,
      method = "BFGS",
      control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-6, k_free))
    )
    u_g <- fit_g$par
    w_last_g <- (-1.0 - sum(d_free * u_g)) / d_last
    l_g <- c(-u_g, -w_last_g, 1.0)
    est_g <- sum(l_g * beta_hat)
    estimates[g] <- est_g
    ci_lower[g] <- est_g - half_lengths[g]
    ci_upper[g] <- est_g + half_lengths[g]
  }

  structure(
    list(
      M_grid = M_grid,
      estimates = estimates,
      half_lengths = half_lengths,
      ci_lower = ci_lower,
      ci_upper = ci_upper
    ),
    class = "honest_did"
  )
}

summary.honest_did <- function(object) {
  c(object$estimates[1L], object$half_lengths[1L], object$ci_lower[1L], object$ci_upper[1L])
}
