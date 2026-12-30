# =============================================================================
# Paper 05: Conformalized Survival Analysis (Survival / Right-Censoring)
# Citation: Candes, E. J., Lei, L., & Ren, Z. (2023). "Conformalized Survival
#           Analysis." Journal of the Royal Statistical Society: Series B,
#           85(1), 24-45.
# Provenance: Tier A (MIT-licensed attribution to `cfsurvival`,
#             zhimeir/cfsurvival; minimal self-contained base-R AFT + IPCW
#             weighted conformal lower predictive bound core from Section 2-3).
# Primary Constructs: nlminb (HyperDual exact 2nd-order Newton), dnorm/pnorm
#                     tail log-likelihoods, order/cumsum/which, vapply.
# =============================================================================

cfsurvival_lpb <- function(X_tr, time_tr, event_tr, X_cal, time_cal, event_cal, X_test, c0, alpha) {
  p <- ncol(X_tr)
  n_cal <- nrow(X_cal)
  n_test <- nrow(X_test)
  log_t_tr <- log(time_tr)
  cens_tr <- 1.0 - event_tr

  # Step 1: Log-Normal AFT survival model log(T) | X ~ N(X * beta, exp(2 * log_sig))
  # via nlminb (exact dnorm/pnorm log-likelihood lowered to HyperDual / ReverseGraph!).
  aft_surv_nll <- function(par) {
    beta <- par[1L:p]
    sigma <- exp(par[p + 1L])
    mu <- as.vector(X_tr %*% beta)
    ll_obs <- dnorm(log_t_tr, mean = mu, sd = sigma, log = TRUE)
    ll_cen <- pnorm(log_t_tr, mean = mu, sd = sigma, lower.tail = FALSE, log.p = TRUE)
    -sum(event_tr * ll_obs + cens_tr * ll_cen) + 0.5 * 1e-4 * sum(par^2)
  }
  init_aft <- c(rep(0.0, p), 0.0)
  fit_surv <- nlminb(start = init_aft, objective = aft_surv_nll)
  beta_surv <- fit_surv$par[1L:p]
  sigma_surv <- exp(fit_surv$par[p + 1L])

  # Step 2: Log-Normal AFT censoring model log(C) | X ~ N(X * gamma, exp(2 * log_tau))
  # with censoring indicator cens_tr = 1 - event_tr via nlminb.
  aft_cens_nll <- function(par) {
    gamma <- par[1L:p]
    tau_c <- exp(par[p + 1L])
    mu_c <- as.vector(X_tr %*% gamma)
    ll_c_obs <- dnorm(log_t_tr, mean = mu_c, sd = tau_c, log = TRUE)
    ll_c_cen <- pnorm(log_t_tr, mean = mu_c, sd = tau_c, lower.tail = FALSE, log.p = TRUE)
    -sum(cens_tr * ll_c_obs + event_tr * ll_c_cen) + 0.5 * 1e-4 * sum(par^2)
  }
  fit_cens <- nlminb(start = init_aft, objective = aft_cens_nll)
  gamma_cens <- fit_cens$par[1L:p]
  tau_cens <- exp(fit_cens$par[p + 1L])

  # Step 3: Filter calibration fold to subpopulation {i : time_cal >= c0} (Type-I cutoff c0)
  # with IPCW weights w_i = 1 / P(C >= c0 | X_i).
  n_sub <- 0L
  for (i in seq_len(n_cal)) {
    if (time_cal[i] >= c0 || event_cal[i] > 0.5) {
      n_sub <- n_sub + 1L
    }
  }
  X_sub <- matrix(0.0, n_sub, p)
  t_sub <- numeric(n_sub)
  ks <- 1L
  for (i in seq_len(n_cal)) {
    if (time_cal[i] >= c0 || event_cal[i] > 0.5) {
      for (j in seq_len(p)) {
        X_sub[ks, j] <- X_cal[i, j]
      }
      t_sub[ks] <- min(time_cal[i], c0)
      ks <- ks + 1L
    }
  }

  z_alpha <- qnorm(alpha)
  log_c0 <- log(c0)

  # Conditional alpha-quantile of log(T) | X and nonconformity score V_i = q_hat(X_i) - log(min(T_i, c0)).
  q_cal <- as.vector(X_sub %*% beta_surv) + sigma_surv * z_alpha
  scores_cal <- q_cal - log(t_sub)

  # Inverse-probability-of-censoring weights G_hat(c0 | X) = P(C >= c0 | X).
  mu_c_cal <- as.vector(X_sub %*% gamma_cens)
  g_cal <- pmax(pnorm(log_c0, mean = mu_c_cal, sd = tau_cens, lower.tail = FALSE), 0.02)
  w_cal <- 1.0 / g_cal

  ord <- order(scores_cal)
  v_sorted <- scores_cal[ord]
  w_sorted <- w_cal[ord]
  w_cum <- cumsum(w_sorted)
  w_sum <- sum(w_sorted)

  # Step 4: Weighted conformal lower predictive bounds (LPB) for test patients via vapply!
  q_test <- as.vector(X_test %*% beta_surv) + sigma_surv * z_alpha
  mu_c_test <- as.vector(X_test %*% gamma_cens)
  g_test <- pmax(pnorm(log_c0, mean = mu_c_test, sd = tau_cens, lower.tail = FALSE), 0.02)
  w_test <- 1.0 / g_test

  eta_test <- vapply(seq_len(n_test), function(idx) {
    denom <- w_sum + w_test[idx]
    target <- (1.0 - alpha) * denom
    hit <- which(w_cum >= target)
    if (length(hit) > 0L) {
      v_sorted[hit[1L]]
    } else {
      v_sorted[n_sub]
    }
  }, numeric(1))

  lpb <- pmin(exp(q_test - eta_test), c0)

  list(
    lpb = lpb,
    beta_surv = beta_surv,
    sigma_surv = sigma_surv,
    gamma_cens = gamma_cens,
    tau_cens = tau_cens,
    eta_test = eta_test
  )
}
