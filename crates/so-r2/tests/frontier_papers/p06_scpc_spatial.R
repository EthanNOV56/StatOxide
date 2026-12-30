# =============================================================================
# Paper 06: Spatial Correlation Robust Inference (SCPC) (Spatial Econometrics)
# Citation: Muller, U. K., & Watson, M. W. (2022). "Spatial Correlation Robust
#           Inference." Econometrica, 90(6), 2901-2935.
# Provenance: Tier B (Clean-Room implementation written strictly from published
#             Section 2-3 equations; zero GPL source code).
# Primary Constructs: pairwise Euclidean distance matrix, eigen(symmetric=TRUE)
#                     (SymEigSolver), optimize(1D), integrate (quad_adaptive),
#                     uniroot for SCPC critical value calibration.
# =============================================================================

scpc_spatial_inference <- function(coords, x, u, q, c_bar, c_max, alpha) {
  n <- nrow(coords)

  # Step 1: Pairwise Euclidean distance matrix D_{ij} = ||s_i - s_j||_2
  # and benchmark exponential spatial covariance Sigma_{ij}(c_bar) = exp(-c_bar * D_{ij}).
  D_mat <- matrix(0.0, n, n)
  Sigma_bar <- matrix(0.0, n, n)
  for (i in seq_len(n)) {
    for (j in seq_len(n)) {
      dx <- coords[i, 1L] - coords[j, 1L]
      dy <- coords[i, 2L] - coords[j, 2L]
      dij <- sqrt(dx^2 + dy^2)
      D_mat[i, j] <- dij
      Sigma_bar[i, j] <- exp(-c_bar * dij)
    }
  }

  # Step 2: Leading q spatial principal components W = [w_1, ..., w_q] via SymEigSolver.
  eig <- eigen(Sigma_bar, symmetric = TRUE)
  W <- matrix(0.0, n, q)
  eig_top <- numeric(q)
  for (k in seq_len(q)) {
    eig_top[k] <- eig$values[k]
    for (i in seq_len(n)) {
      W[i, k] <- eig$vectors[i, k]
    }
  }

  # Step 3: SCPC t-statistic on regression score vector z_i = x_i * u_i.
  z <- x * u
  z_bar <- mean(z)
  w_proj <- as.vector(crossprod(W, z))
  # SCPC variance estimator: (1 / q) * sum_{k=1}^q (w_k' z)^2 scaled by 1 / n.
  omega2_scpc <- sum(w_proj^2) / (q * n)
  se_scpc <- sqrt(omega2_scpc / n)
  t_stat <- z_bar / se_scpc

  # Step 4: Profile worst-case variance-ratio inflation rho(c) over c in [0.05, c_max]
  # using 1D Brent maximization (`optimize`).
  rho_fn <- function(c_val) {
    S_c <- exp(-c_val * D_mat)
    ones <- rep(1.0, n)
    num <- sum(ones * as.vector(S_c %*% ones)) / n
    SW <- S_c %*% W
    tr_wsw <- 0.0
    for (k in seq_len(q)) {
      for (i in seq_len(n)) {
        tr_wsw <- tr_wsw + W[i, k] * SW[i, k]
      }
    }
    denom <- tr_wsw / q
    num / max(denom, 1e-12)
  }
  opt_c <- optimize(rho_fn, lower = 0.05, upper = c_max, maximum = TRUE, tol = 1e-10)
  c_worst <- opt_c$maximum
  rho_worst <- opt_c$objective

  # Step 5: Compute worst-case SCPC critical value via adaptive quadrature (`integrate`)
  # on the Student-t(q) scale-inflated density + `uniroot` inversion.
  scale_worst <- sqrt(max(rho_worst, 1.0))
  q_f <- q * 1.0
  log_c_t <- lgamma(0.5 * (q_f + 1.0)) - lgamma(0.5 * q_f) - 0.5 * log(q_f * pi)
  t_pdf_integral <- function(cv) {
    lim <- cv / scale_worst
    qres <- integrate(
      function(t_val) exp(log_c_t - 0.5 * (q_f + 1.0) * log(1.0 + (t_val^2) / q_f)),
      lower = 0.0,
      upper = lim
    )
    2.0 * qres$value - (1.0 - alpha)
  }
  cv_upper <- scale_worst * qt(1.0 - 0.5 * alpha, df = q) * 1.5 + 2.0
  rt_cv <- uniroot(t_pdf_integral, lower = 0.1, upper = cv_upper, tol = 1e-10)
  cv_scpc <- rt_cv$root

  list(
    z_bar = z_bar,
    se_scpc = se_scpc,
    t_stat = t_stat,
    c_worst = c_worst,
    rho_worst = rho_worst,
    cv_scpc = cv_scpc,
    ci_lower = z_bar - cv_scpc * se_scpc,
    ci_upper = z_bar + cv_scpc * se_scpc,
    eig_top = eig_top
  )
}
