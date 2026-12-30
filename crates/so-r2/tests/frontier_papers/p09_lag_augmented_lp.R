# =============================================================================
# Paper 09: Lag-Augmented Local Projection Inference (Macro Time Series)
# Citation: Montiel Olea, J. L., & Plagborg-Moller, M. (2021). "Local
#           Projection Inference Is Simpler and More Robust Than You Think."
#           Econometrica, 89(4), 1789-1823.
# Provenance: Tier B (Clean-Room implementation written strictly from published
#             Section 2-3 equations; zero GPL source code).
# Primary Constructs: lag-matrix construction loops, qr.solve (ColPivQrSolver),
#                     Eicker-Huber-White HC1 sandwich SEs (no HAC tuning!),
#                     vapply over horizons h = 0..H, S3 summary & confint.
# =============================================================================

lag_augmented_lp <- function(y, x, W, p_lags, H, alpha) {
  T_len <- length(y)
  kw <- ncol(W)
  # Regressors at each horizon h: [1, x_t, y_{t-1..t-p}, x_{t-1..t-p}, W_{t-1..t-p}]
  k_reg <- 2L + (2L + kw) * p_lags
  n_h <- H + 1L
  z_crit <- qnorm(1.0 - 0.5 * alpha)

  irf <- numeric(n_h)
  se_hc1 <- numeric(n_h)
  t_stats <- numeric(n_h)
  ci_lower <- numeric(n_h)
  ci_upper <- numeric(n_h)

  # Compute lag-augmented local projections across horizons h = 0, 1, ..., H.
  for (h_idx in seq_len(n_h)) {
    h <- h_idx - 1L
    t_start <- p_lags + 1L
    t_end <- T_len - h
    n_obs <- t_end - t_start + 1L

    Z <- matrix(0.0, n_obs, k_reg)
    y_h <- numeric(n_obs)

    for (row_i in seq_len(n_obs)) {
      t <- t_start + row_i - 1L
      y_h[row_i] <- y[t + h]
      Z[row_i, 1L] <- 1.0
      Z[row_i, 2L] <- x[t]
      col_pos <- 3L
      for (ell in seq_len(p_lags)) {
        Z[row_i, col_pos] <- y[t - ell]
        col_pos <- col_pos + 1L
        Z[row_i, col_pos] <- x[t - ell]
        col_pos <- col_pos + 1L
        for (c_w in seq_len(kw)) {
          Z[row_i, col_pos] <- W[t - ell, c_w]
          col_pos <- col_pos + 1L
        }
      }
    }

    # Exact QR least-squares solve + Eicker-Huber-White HC1 variance (Theorem 1).
    beta_h <- qr.solve(Z, y_h)
    resid_h <- y_h - as.vector(Z %*% beta_h)
    ztz_inv <- solve(crossprod(Z))
    # Weighted meat matrix Z' diag(resid^2) Z.
    Z_w <- sweep(Z, 1, resid_h^2, "*")
    meat <- crossprod(Z, Z_w)
    hc1_scale <- (n_obs * 1.0) / ((n_obs - k_reg) * 1.0)
    vcov_h <- hc1_scale * (ztz_inv %*% meat %*% ztz_inv)

    b_shock <- beta_h[2L]
    se_shock <- sqrt(vcov_h[2L, 2L])
    irf[h_idx] <- b_shock
    se_hc1[h_idx] <- se_shock
    t_stats[h_idx] <- b_shock / se_shock
    ci_lower[h_idx] <- b_shock - z_crit * se_shock
    ci_upper[h_idx] <- b_shock + z_crit * se_shock
  }

  # Simultaneous Bonferroni sup-t band across horizons h = 0..H (parallel vapply demo).
  z_simul <- qnorm(1.0 - 0.5 * alpha / n_h)
  simul_half <- vapply(seq_len(n_h), function(k) z_simul * se_hc1[k], numeric(1))

  structure(
    list(
      irf = irf,
      se_hc1 = se_hc1,
      t_stats = t_stats,
      ci_lower = ci_lower,
      ci_upper = ci_upper,
      simul_lower = irf - simul_half,
      simul_upper = irf + simul_half
    ),
    class = "lp_fit"
  )
}

summary.lp_fit <- function(object) {
  c(object$irf[1L], object$se_hc1[1L], object$t_stats[1L])
}

confint.lp_fit <- function(object) {
  c(object$ci_lower[1L], object$ci_upper[1L], object$simul_lower[1L], object$simul_upper[1L])
}
