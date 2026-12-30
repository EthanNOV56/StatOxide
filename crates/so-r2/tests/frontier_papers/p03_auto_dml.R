# =============================================================================
# Paper 03: Automatic Debiased Machine Learning (Causal / DoubleML)
# Citation: Chernozhukov, V., Newey, W. K., & Singh, R. (2022). "Automatic
#           Debiased Machine Learning of Causal and Structural Effects."
#           Econometrica, 90(3), 967-1027.
# Provenance: Tier B (Clean-Room implementation written strictly from published
#             Section 2-3 equations; zero GPL source code).
# Primary Constructs: K-fold cross-fitting loops, empirical Riesz loss via
#                     optim(BFGS, ReverseGraph), crossprod/solve, and explicit
#                     influence-function contributions for AutoInfer 2.0.
# =============================================================================

auto_dml_ate <- function(X, D, Y, n_folds, lambda_g, lambda_r) {
  n <- nrow(X)
  p <- ncol(X)
  # Interacted dictionary b(D, X) = [1, D, X, D * X] of dimension q = 2 + 2*p.
  q <- 2L + 2L * p

  B <- matrix(0.0, n, q)
  M_mat <- matrix(0.0, n, q)
  for (i in seq_len(n)) {
    di <- D[i]
    B[i, 1L] <- 1.0
    B[i, 2L] <- di
    M_mat[i, 2L] <- 1.0
    for (j in seq_len(p)) {
      xij <- X[i, j]
      B[i, 2L + j] <- xij
      B[i, 2L + p + j] <- di * xij
      M_mat[i, 2L + p + j] <- xij
    }
  }

  # Deterministic K-fold cross-fitting partition.
  psi <- numeric(n)
  alpha_hat <- numeric(n)
  gamma_hat_y <- numeric(n)
  eye_q <- diag(q)

  for (k in seq_len(n_folds)) {
    # Count training and validation sizes for fold k.
    n_tr <- 0L
    n_va <- 0L
    for (i in seq_len(n)) {
      f_i <- ((i - 1L) %% n_folds) + 1L
      if (f_i == k) {
        n_va <- n_va + 1L
      } else {
        n_tr <- n_tr + 1L
      }
    }

    B_tr <- matrix(0.0, n_tr, q)
    M_tr <- matrix(0.0, n_tr, q)
    Y_tr <- numeric(n_tr)
    B_va <- matrix(0.0, n_va, q)
    M_va <- matrix(0.0, n_va, q)
    Y_va <- numeric(n_va)

    it <- 1L
    iv <- 1L
    for (i in seq_len(n)) {
      f_i <- ((i - 1L) %% n_folds) + 1L
      if (f_i == k) {
        for (j in seq_len(q)) {
          B_va[iv, j] <- B[i, j]
          M_va[iv, j] <- M_mat[i, j]
        }
        Y_va[iv] <- Y[i]
        iv <- iv + 1L
      } else {
        for (j in seq_len(q)) {
          B_tr[it, j] <- B[i, j]
          M_tr[it, j] <- M_mat[i, j]
        }
        Y_tr[it] <- Y[i]
        it <- it + 1L
      }
    }

    # Outcome regression learner gamma^{(-k)} via ridge regression.
    G_tr <- crossprod(B_tr) / n_tr
    by_tr <- as.vector(crossprod(B_tr, Y_tr)) / n_tr
    gamma_k <- solve(G_tr + lambda_g * eye_q, by_tr)

    # Automatic Riesz representer learner rho^{(-k)} minimizing Eq. (2.4):
    #   L(rho) = rho' G_tr rho - 2 m_tr' rho + lambda_r * ||rho||_2^2
    m_tr <- colMeans(M_tr)
    riesz_loss <- function(rho) {
      g_rho <- as.vector(G_tr %*% rho)
      sum(rho * g_rho) - 2.0 * sum(m_tr * rho) + lambda_r * sum(rho^2)
    }
    fit_r <- optim(par = rep(0.0, q), fn = riesz_loss, method = "BFGS")
    rho_k <- fit_r$par

    # Out-of-fold Neyman-orthogonal debiased scores psi_i.
    m_pred <- as.vector(M_va %*% gamma_k)
    g_pred <- as.vector(B_va %*% gamma_k)
    a_pred <- as.vector(B_va %*% rho_k)

    iv2 <- 1L
    for (i in seq_len(n)) {
      f_i <- ((i - 1L) %% n_folds) + 1L
      if (f_i == k) {
        alpha_hat[i] <- a_pred[iv2]
        gamma_hat_y[i] <- g_pred[iv2]
        psi[i] <- m_pred[iv2] + a_pred[iv2] * (Y_va[iv2] - g_pred[iv2])
        iv2 <- iv2 + 1L
      }
    }
  }

  theta_hat <- mean(psi)
  # Signed per-observation influence-function contributions summing to 0.
  contrib_vec <- (psi - theta_hat) / n
  se_hat <- sqrt(sum(contrib_vec^2))
  z95 <- qnorm(0.975)

  contributions <- matrix(0.0, n, 1L)
  for (i in seq_len(n)) {
    contributions[i, 1L] <- contrib_vec[i]
  }

  list(
    coef = c(theta_hat),
    estimate = theta_hat,
    se = se_hat,
    ci_lower = theta_hat - z95 * se_hat,
    ci_upper = theta_hat + z95 * se_hat,
    contributions = contributions
  )
}
