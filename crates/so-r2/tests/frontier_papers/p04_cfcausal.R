# =============================================================================
# Paper 04: Conformal Inference of Counterfactuals & Individual Treatment Effects
# Citation: Lei, L., & Candes, E. J. (2021). "Conformal Inference of
#           Counterfactuals and Individual Treatment Effects."
#           Journal of the Royal Statistical Society: Series B, 83(5), 911-938.
# Provenance: Tier A (MIT-licensed attribution to `cfcausal`,
#             lihualei71/cfcausal; minimal self-contained base-R CQR weighted
#             conformal counterfactual core implementing Section 2-3).
# Primary Constructs: optim(ReverseGraph + softplus hardening) for propensity,
#                     optim(ForwardDual via ifelse check loss) for quantile reg,
#                     order/cumsum/which weighted quantiles, vapply, S3 predict.
# =============================================================================

cfcausal_ite <- function(X_tr, Y_tr, T_tr, X_cal, Y_cal, T_cal, X_test, alpha) {
  p <- ncol(X_tr)
  n_cal <- nrow(X_cal)
  n_test <- nrow(X_test)
  tau_lo <- 0.5 * alpha
  tau_hi <- 1.0 - 0.5 * alpha

  # Step 1: Logistic propensity model e(X) = P(T = 1 | X) via optim (ReverseGraph + softplus!).
  prop_nll <- function(gamma) {
    eta <- as.vector(X_tr %*% gamma)
    sum(log(1.0 + exp(eta)) - T_tr * eta) + 0.5 * 1e-4 * sum(gamma^2)
  }
  fit_prop <- optim(
    par = rep(0.0, p),
    fn = prop_nll,
    method = "BFGS",
    control = list(reltol = 1e-12, maxit = 500L)
  )
  gamma_hat <- fit_prop$par

  # Extract treated training subset for Y(1) quantile regressions.
  n_tr <- nrow(X_tr)
  n_tr1 <- 0L
  for (i in seq_len(n_tr)) {
    if (T_tr[i] > 0.5) {
      n_tr1 <- n_tr1 + 1L
    }
  }
  X_tr1 <- matrix(0.0, n_tr1, p)
  Y_tr1 <- numeric(n_tr1)
  k1 <- 1L
  for (i in seq_len(n_tr)) {
    if (T_tr[i] > 0.5) {
      for (j in seq_len(p)) {
        X_tr1[k1, j] <- X_tr[i, j]
      }
      Y_tr1[k1] <- Y_tr[i]
      k1 <- k1 + 1L
    }
  }

  # Step 2: Lower and upper quantile regression via Huber-smoothed pinball loss (ForwardDual!).
  h_eps <- 0.02
  qr_loss_lo <- function(beta) {
    r <- Y_tr1 - as.vector(X_tr1 %*% beta)
    ar <- abs(r)
    huber_r <- ifelse(ar <= h_eps, 0.5 * r^2 / h_eps, ar - 0.5 * h_eps)
    sum(0.5 * huber_r + (tau_lo - 0.5) * r) + 0.5 * 1e-4 * sum(beta^2)
  }
  fit_qlo <- optim(
    par = rep(0.0, p),
    fn = qr_loss_lo,
    method = "BFGS",
    control = list(reltol = 1e-12, maxit = 500L)
  )
  beta_lo <- fit_qlo$par

  qr_loss_hi <- function(beta) {
    r <- Y_tr1 - as.vector(X_tr1 %*% beta)
    ar <- abs(r)
    huber_r <- ifelse(ar <= h_eps, 0.5 * r^2 / h_eps, ar - 0.5 * h_eps)
    sum(0.5 * huber_r + (tau_hi - 0.5) * r) + 0.5 * 1e-4 * sum(beta^2)
  }
  fit_qhi <- optim(
    par = rep(0.0, p),
    fn = qr_loss_hi,
    method = "BFGS",
    control = list(reltol = 1e-12, maxit = 500L)
  )
  beta_hi <- fit_qhi$par

  # Step 3: CQR nonconformity scores & likelihood-ratio weights on treated calibration units.
  n_cal1 <- 0L
  for (i in seq_len(n_cal)) {
    if (T_cal[i] > 0.5) {
      n_cal1 <- n_cal1 + 1L
    }
  }
  X_cal1 <- matrix(0.0, n_cal1, p)
  Y_cal1 <- numeric(n_cal1)
  kc <- 1L
  for (i in seq_len(n_cal)) {
    if (T_cal[i] > 0.5) {
      for (j in seq_len(p)) {
        X_cal1[kc, j] <- X_cal[i, j]
      }
      Y_cal1[kc] <- Y_cal[i]
      kc <- kc + 1L
    }
  }

  qlo_cal <- as.vector(X_cal1 %*% beta_lo)
  qhi_cal <- as.vector(X_cal1 %*% beta_hi)
  scores_cal <- pmax(qlo_cal - Y_cal1, Y_cal1 - qhi_cal)

  eta_cal <- as.vector(X_cal1 %*% gamma_hat)
  e_cal <- pmax(pmin(1.0 / (1.0 + exp(-eta_cal)), 0.98), 0.02)
  w_cal <- 1.0 / e_cal

  # Sort calibration scores and align weights once.
  ord <- order(scores_cal)
  v_sorted <- scores_cal[ord]
  w_sorted <- w_cal[ord]
  w_cum <- cumsum(w_sorted)
  w_sum <- sum(w_sorted)

  # Step 4: Weighted conformal quantile for every test point via vapply!
  eta_test_prop <- as.vector(X_test %*% gamma_hat)
  e_test <- pmax(pmin(1.0 / (1.0 + exp(-eta_test_prop)), 0.98), 0.02)
  w_test <- 1.0 / e_test
  qlo_test <- as.vector(X_test %*% beta_lo)
  qhi_test <- as.vector(X_test %*% beta_hi)

  eta_conf <- vapply(seq_len(n_test), function(idx) {
    denom <- w_sum + w_test[idx]
    target <- (1.0 - alpha) * denom
    hit <- which(w_cum >= target)
    if (length(hit) > 0L) {
      v_sorted[hit[1L]]
    } else {
      v_sorted[n_cal1]
    }
  }, numeric(1))

  lower_ci <- qlo_test - eta_conf
  upper_ci <- qhi_test + eta_conf

  structure(
    list(
      lower = lower_ci,
      upper = upper_ci,
      q_lo = qlo_test,
      q_hi = qhi_test,
      eta = eta_conf,
      propensity_coef = gamma_hat,
      beta_lo = beta_lo,
      beta_hi = beta_hi
    ),
    class = "cfcausal_fit"
  )
}

predict.cfcausal_fit <- function(object, X_new) {
  0.5 * (as.vector(X_new %*% object$beta_lo) + as.vector(X_new %*% object$beta_hi))
}
