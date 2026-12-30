# =============================================================================
# Paper 01: Synthetic Difference-in-Differences (DiD / Panel)
# Citation: Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W., &
#           Wager, S. (2021). "Synthetic Difference-in-Differences."
#           American Economic Review, 111(12), 4088-4118.
# Provenance: Tier A (Permissive BSD-3-Clause attribution to `synthdid`,
#             synth-inference/synthdid; minimal self-contained base-R core
#             implementing Eq. (1)-(4) and Algorithm 3 fixed-weight jackknife).
# Primary Constructs: optim(BFGS), logsumexp simplex softmax, crossprod,
#                     vapply (Rayon --parallel candidate), S3 vcov & summary.
# =============================================================================

synthdid_fit <- function(Y, N0, T0) {
  N <- nrow(Y)
  T_tot <- ncol(Y)
  N1 <- N - N0
  T1 <- T_tot - T0

  # Partition panel matrix Y into control/treated x pre/post blocks.
  Y00 <- matrix(0.0, N0, T0)
  for (i in seq_len(N0)) {
    for (t in seq_len(T0)) {
      Y00[i, t] <- Y[i, t]
    }
  }

  # Mean treated outcome in each pre-treatment period (length T0).
  y_tr_pre <- numeric(T0)
  for (t in seq_len(T0)) {
    s <- 0.0
    for (i in seq_len(N1)) {
      s <- s + Y[N0 + i, t]
    }
    y_tr_pre[t] <- s / N1
  }

  # Mean post-treatment outcome for each control unit (length N0).
  y_co_post <- numeric(N0)
  for (i in seq_len(N0)) {
    s <- 0.0
    for (t in seq_len(T1)) {
      s <- s + Y[i, T0 + t]
    }
    y_co_post[i] <- s / T1
  }

  # Grand mean of treated units in post-treatment periods.
  y_tr_post_mean <- 0.0
  for (i in seq_len(N1)) {
    for (t in seq_len(T1)) {
      y_tr_post_mean <- y_tr_post_mean + Y[N0 + i, T0 + t]
    }
  }
  y_tr_post_mean <- y_tr_post_mean / (N1 * T1)

  # Noise level sigma from control pre-treatment first differences (Eq. 5).
  n_diff <- N0 * (T0 - 1L)
  diffs <- numeric(n_diff)
  k <- 1L
  for (i in seq_len(N0)) {
    for (t in 2L:T0) {
      diffs[k] <- Y00[i, t] - Y00[i, t - 1L]
      k <- k + 1L
    }
  }
  sigma_hat <- sd(diffs)
  zeta <- ((N1 * T1)^0.25) * sigma_hat
  zeta_time <- 1e-4 * sigma_hat

  # Step 1: Simplex-regularized unit weights omega via softmax parameterization.
  # par = c(omega_0, logits[1..N0]); log(sum(exp(u))) triggers logsumexp hardening!
  omega_obj <- function(par) {
    w0 <- par[1L]
    u <- par[2L:(N0 + 1L)]
    lse <- log(sum(exp(u)))
    w <- exp(u - lse)
    pred <- w0 + as.vector(crossprod(Y00, w))
    r <- pred - y_tr_pre
    sum(r^2) + (zeta^2) * T0 * sum(w^2) + 1e-6 * sum(u^2)
  }
  init_w <- rep(0.0, N0 + 1L)
  fit_w <- optim(
    par = init_w,
    fn = omega_obj,
    method = "BFGS",
    control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-6, N0 + 1L))
  )
  u_hat <- fit_w$par[2L:(N0 + 1L)]
  lse_u <- log(sum(exp(u_hat)))
  omega_hat <- exp(u_hat - lse_u)

  # Step 2: Simplex-regularized time weights lambda via softmax parameterization.
  lambda_obj <- function(par) {
    l0 <- par[1L]
    v <- par[2L:(T0 + 1L)]
    lse <- log(sum(exp(v)))
    lam <- exp(v - lse)
    pred <- l0 + as.vector(Y00 %*% lam)
    r <- pred - y_co_post
    sum(r^2) + (zeta_time^2) * N0 * sum(lam^2) + 1e-6 * sum(v^2)
  }
  init_l <- rep(0.0, T0 + 1L)
  fit_l <- optim(
    par = init_l,
    fn = lambda_obj,
    method = "BFGS",
    control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-6, T0 + 1L))
  )
  v_hat <- fit_l$par[2L:(T0 + 1L)]
  lse_v <- log(sum(exp(v_hat)))
  lambda_hat <- exp(v_hat - lse_v)

  # Step 3: SDID point estimate tau_hat (Arkhangelsky et al. Eq. 1).
  co_pre_weighted <- as.vector(Y00 %*% lambda_hat)
  co_diff <- y_co_post - co_pre_weighted
  tr_diff <- y_tr_post_mean - sum(y_tr_pre * lambda_hat)
  tau_hat <- tr_diff - sum(omega_hat * co_diff)

  # Step 4: Leave-one-control-unit-out fixed-weight jackknife (Algorithm 3).
  jk_taus <- vapply(seq_len(N0), function(drop_i) {
    denom <- 1.0 - omega_hat[drop_i]
    num <- sum(omega_hat * co_diff) - omega_hat[drop_i] * co_diff[drop_i]
    tr_diff - num / denom
  }, numeric(1))
  jk_mean <- mean(jk_taus)
  jk_var <- ((N0 - 1.0) / N0) * sum((jk_taus - jk_mean)^2)
  se_jk <- sqrt(jk_var)

  structure(
    list(
      tau = tau_hat,
      se = se_jk,
      omega = omega_hat,
      lambda = lambda_hat,
      zeta = zeta,
      jk_taus = jk_taus
    ),
    class = "synthdid_fit"
  )
}

vcov.synthdid_fit <- function(object) {
  object$se^2
}

summary.synthdid_fit <- function(object) {
  z_val <- object$tau / object$se
  p_val <- 2.0 * pnorm(-abs(z_val))
  c(object$tau, object$se, z_val, p_val)
}
