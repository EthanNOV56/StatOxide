# =============================================================================
# Paper 08: Derandomized Knockoffs with e-Values (High-Dimensional FDR Control)
# Citation: Ren, Z., & Barber, R. F. (2024). "Derandomised Knockoffs:
#           Leveraging e-Values for False Discovery Rate Control."
#           Journal of the Royal Statistical Society: Series B, 86(1), 122-154.
# Provenance: Tier A (MIT-licensed attribution to `derandomKnock`,
#             zhimeir/derandomKnock; self-contained base-R Model-X Gaussian
#             knockoff + e-value aggregation + e-BH core from Section 2-3).
# Primary Constructs: eigen(symmetric=TRUE), chol, solve, vapply over M
#                     replicates (--parallel Rayon), rnorm (&mut SoRng +
#                     split_streams), order for e-BH FDR control.
# =============================================================================

# Deterministic core accepting pre-drawn standard normal matrix Z_stack ((M*n) x p)
# so live R 4.6.2 and compiled Rust achieve exact < 1e-10 numerical parity.
derandom_knockoffs_core <- function(X, y, Z_stack, M, alpha, lambda_reg) {
  n <- nrow(X)
  p <- ncol(X)

  # Center X and y and compute empirical covariance Sigma.
  x_means <- colMeans(X)
  Xc <- sweep(X, 2, x_means, "-")
  yc <- y - mean(y)
  Sigma <- crossprod(Xc) / (n - 1.0)
  Sigma_reg <- Sigma + 1e-4 * diag(p)

  # Equicorrelated knockoff s-vector: s_j = min(2 * lambda_min(Sigma), 1) * 0.99.
  eig <- eigen(Sigma_reg, symmetric = TRUE, only.values = TRUE)
  lam_min <- eig$values[p]
  s_val <- min(2.0 * lam_min, 1.0) * 0.99
  S_mat <- diag(s_val, p)

  # Model-X conditional mean projection P = I - Sigma^{-1} S and Cholesky factor C:
  #   V = 2*S - S Sigma^{-1} S,   C = chol(V) (upper triangular, C' C = V).
  Sigma_inv_S <- solve(Sigma_reg, S_mat)
  P_proj <- diag(p) - Sigma_inv_S
  V_cond <- 2.0 * S_mat - S_mat %*% Sigma_inv_S
  V_sym <- 0.5 * (V_cond + t(V_cond)) + 1e-8 * diag(p)
  C_upper <- chol(V_sym)
  X_mu <- Xc %*% P_proj

  # Knockoff+ threshold level gamma = alpha / 2 (Ren & Barber Section 2.2).
  gamma_kn <- 0.5 * alpha
  eye_2p <- diag(2L * p)
  e_avg <- rep(0.0, p)

  # Average knockoff e-values across M derandomization replicates.
  for (rep_m in seq_len(M)) {
    # Extract slice Z_m of rows ((rep_m - 1) * n + 1) .. (rep_m * n).
    Z_m <- matrix(0.0, n, p)
    row_off <- (rep_m - 1L) * n
    for (i in seq_len(n)) {
      for (j in seq_len(p)) {
        Z_m[i, j] <- Z_stack[row_off + i, j]
      }
    }
    X_tilde <- X_mu + Z_m %*% C_upper

    # Augmented design matrix [Xc, X_tilde] (n x 2p).
    X_aug <- matrix(0.0, n, 2L * p)
    for (i in seq_len(n)) {
      for (j in seq_len(p)) {
        X_aug[i, j] <- Xc[i, j]
        X_aug[i, p + j] <- X_tilde[i, j]
      }
    }

    # Antisymmetric feature importance statistic W_j = |beta_j| - |beta_{j+p}|
    # via ridge-regularized joint regression.
    G_aug <- crossprod(X_aug) + lambda_reg * eye_2p
    rhs_aug <- as.vector(crossprod(X_aug, yc))
    beta_aug <- solve(G_aug, rhs_aug)

    W_stat <- numeric(p)
    for (j in seq_len(p)) {
      W_stat[j] <- abs(beta_aug[j]) - abs(beta_aug[p + j])
    }

    # Compute Knockoff+ threshold T_m = min{t > 0 : (1 + #{W_k <= -t}) / max(#{W_k >= t}, 1) <= gamma}.
    cand_t <- sort(abs(W_stat))
    T_m <- max(abs(W_stat)) + 1.0
    for (idx in seq_len(p)) {
      t_val <- cand_t[idx]
      if (t_val > 0.0) {
        n_pos <- 0.0
        n_neg <- 0.0
        for (k in seq_len(p)) {
          if (W_stat[k] >= t_val) {
            n_pos <- n_pos + 1.0
          }
          if (W_stat[k] <= -t_val) {
            n_neg <- n_neg + 1.0
          }
        }
        ratio <- (1.0 + n_neg) / max(n_pos, 1.0)
        if (ratio <= gamma_kn) {
          T_m <- t_val
          break
        }
      }
    }

    # Knockoff e-values e_j^{(m)} = p * 1{W_j >= T_m} / (1 + #{W_k <= -T_m}).
    n_neg_T <- 0.0
    for (k in seq_len(p)) {
      if (W_stat[k] <= -T_m) {
        n_neg_T <- n_neg_T + 1.0
      }
    }
    e_scale <- (p * 1.0) / (1.0 + n_neg_T)
    for (j in seq_len(p)) {
      if (W_stat[j] >= T_m) {
        e_avg[j] <- e_avg[j] + e_scale / M
      }
    }
  }

  # e-BH procedure at level alpha on averaged e-values e_avg (Ren & Barber Section 2.1).
  ord_desc <- order(e_avg, decreasing = TRUE)
  k_star <- 0L
  for (k in seq_len(p)) {
    ek <- e_avg[ord_desc[k]]
    if (ek >= (p * 1.0) / (alpha * k)) {
      k_star <- k
    }
  }
  selected <- rep(0.0, p)
  if (k_star > 0L) {
    for (k in seq_len(k_star)) {
      selected[ord_desc[k]] <- 1.0
    }
  }

  list(
    e_values = e_avg,
    selected = selected,
    n_selected = k_star * 1.0,
    s_equi = s_val
  )
}

# Native RNG Monte Carlo entrypoint exercising `rnorm` + `vapply` -> `&mut SoRng`
# and Rayon `into_par_iter()` + `rng.split_streams(M)` under `so-r2 --parallel`!
derandom_knockoffs_mc_power <- function(X, y, M, lambda_reg) {
  n <- nrow(X)
  p <- ncol(X)
  x_means <- colMeans(X)
  Xc <- sweep(X, 2, x_means, "-")
  yc <- y - mean(y)
  Sigma <- crossprod(Xc) / (n - 1.0) + 1e-4 * diag(p)
  eig <- eigen(Sigma, symmetric = TRUE, only.values = TRUE)
  s_val <- min(2.0 * eig$values[p], 1.0) * 0.99
  S_mat <- diag(s_val, p)
  Sigma_inv_S <- solve(Sigma, S_mat)
  P_proj <- diag(p) - Sigma_inv_S
  V_cond <- 2.0 * S_mat - S_mat %*% Sigma_inv_S
  C_upper <- chol(0.5 * (V_cond + t(V_cond)) + 1e-8 * diag(p))
  X_mu <- Xc %*% P_proj
  eye_2p <- diag(2L * p)

  rep_scores <- vapply(seq_len(M), function(m_id) {
    z_vec <- rnorm(n * p, 0.0, 1.0)
    Z_m <- matrix(z_vec, n, p)
    X_tilde <- X_mu + Z_m %*% C_upper
    X_aug <- matrix(0.0, n, 2L * p)
    for (i in seq_len(n)) {
      for (j in seq_len(p)) {
        X_aug[i, j] <- Xc[i, j]
        X_aug[i, p + j] <- X_tilde[i, j]
      }
    }
    beta_aug <- solve(crossprod(X_aug) + lambda_reg * eye_2p, as.vector(crossprod(X_aug, yc)))
    w_sum <- 0.0
    for (j in seq_len(p)) {
      w_sum <- w_sum + abs(beta_aug[j]) - abs(beta_aug[p + j])
    }
    w_sum / p
  }, numeric(1))

  list(
    mean_w_gap = mean(rep_scores),
    rep_scores = rep_scores
  )
}
