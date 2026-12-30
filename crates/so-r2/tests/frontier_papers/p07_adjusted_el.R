# =============================================================================
# Paper 07: High-Dimensional & Adjusted Empirical Likelihood (EL / GMM)
# Citation: Chang, J., Chen, S. X., Tang, C. Y., & Wu, T. T. (2021).
#           "High-Dimensional Empirical Likelihood Inference."
#           Biometrika, 108(1), 127-147.
#           (With Chen, Variyath & Abraham adjusted EL convex-hull guarantee
#           and Owen's C^2 extended logarithm.)
# Provenance: Tier B (Clean-Room implementation written strictly from published
#             Section 2-3 equations; zero GPL source code).
# Primary Constructs: Owen's C^2 piecewise extended log via ifelse,
#                     optim(BFGS, hessian=TRUE) -> HyperDual exact 2nd-order
#                     Newton & dual Hessian, colMeans, pchisq.
# =============================================================================

adjusted_el_fit <- function(G, a_n) {
  n <- nrow(G)
  r <- ncol(G)
  n_aug <- n + 1L

  # Chen-Variyath-Abraham adjusted pseudo-observation g_{n+1} = -a_n * g_bar
  # guarantees 0 lies strictly inside the convex hull of {g_1, ..., g_{n+1}}.
  g_bar <- colMeans(G)
  G_aug <- matrix(0.0, n_aug, r)
  for (i in seq_len(n)) {
    for (j in seq_len(r)) {
      G_aug[i, j] <- G[i, j]
    }
  }
  for (j in seq_len(r)) {
    G_aug[n_aug, j] <- -a_n * g_bar[j]
  }

  # Owen's C^2 quadratic-extended logarithm threshold eps = 1 / (n + 1).
  eps <- 1.0 / (n_aug * 1.0)
  log_eps <- log(eps)

  # Strictly convex dual objective D(lambda) = -sum_{i=1}^{n+1} log_star(1 + g_i' lambda).
  # Maximizing sum log_star <=> minimizing -sum log_star.
  # Lowered under HyperDual -> exact 2nd-order Trust-Region Newton-CG + exact dual Hessian!
  dual_obj <- function(lam) {
    u <- 1.0 + as.vector(G_aug %*% lam)
    u_ratio <- u / eps
    # C^2 piecewise extended log_star(u) matching log, 1/u, and -1/u^2 at u = eps.
    lstar <- ifelse(
      u >= eps,
      log(pmax(u, eps)),
      log_eps - 1.5 + 2.0 * u_ratio - 0.5 * (u_ratio^2)
    )
    -sum(lstar)
  }

  fit <- optim(
    par = rep(0.0, r),
    fn = dual_obj,
    method = "BFGS",
    hessian = TRUE,
    control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-5, r))
  )
  lam_hat <- fit$par
  denom <- 1.0 + as.vector(G_aug %*% lam_hat)
  weights <- 1.0 / (n_aug * denom)

  # Empirical log-likelihood ratio statistic: -2 * log R(theta) = 2 * sum log(1 + g_i' lambda).
  neg2_elr <- 2.0 * sum(log(denom))
  p_value <- pchisq(max(neg2_elr, 0.0), df = r, lower.tail = FALSE)
  dual_hess <- fit$hessian

  list(
    lambda = lam_hat,
    neg2_elr = neg2_elr,
    p_value = p_value,
    weights = weights,
    dual_hessian = dual_hess,
    converged = fit$convergence == 0L
  )
}
