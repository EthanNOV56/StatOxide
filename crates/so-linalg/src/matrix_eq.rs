//! Matrix products (Kronecker, Khatri–Rao), discrete Lyapunov/Sylvester solvers,
//! and Sherman–Morrison–Woodbury low-rank inverse updates.

use crate::map_error;
use linearspan::{Mat, MatRef};
use so_core::SoResult;

/// Compute the Kronecker product $A \otimes B$.
///
/// For $A \in \mathbb{R}^{m_1 \times n_1}$ and $B \in \mathbb{R}^{m_2 \times n_2}$,
/// returns the $(m_1 m_2) \times (n_1 n_2)$ block matrix with $(i, j)$-th block
/// $A_{ij} B$.
pub fn kronecker(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    crate::view::checked_product(linearspan::dense::kronecker(a, b))
}

/// Compute the column-wise Kronecker (Khatri–Rao) product $A \odot B$.
///
/// For $A \in \mathbb{R}^{m_1 \times k}$ and $B \in \mathbb{R}^{m_2 \times k}$,
/// column $j$ of the returned $(m_1 m_2) \times k$ matrix is $A_{:, j} \otimes B_{:, j}$.
///
/// # Errors
///
/// Returns [`so_core::SoError::DimensionMismatch`] if `a.ncols() != b.ncols()`, or
/// [`so_core::SoError::InvalidInput`] if `a.nrows() * b.nrows()` overflows `usize`.
pub fn khatri_rao(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    crate::view::checked_product(linearspan::dense::khatri_rao(a, b))
}

/// Solve the discrete-time Lyapunov equation $X = A X A^\top + Q$ via Smith's
/// quadratically convergent doubling algorithm.
///
/// Requires $A$ to be Schur-stable ($\rho(A) < 1$), as satisfied by stationary
/// VAR and state-space Kalman transition matrices. Each doubling iteration
/// squares $A_k \leftarrow A_k^2$ and accumulates $X_{k+1} = X_k + A_k X_k A_k^\top$
/// using pre-allocated workspace buffers (zero heap allocation inside the loop).
///
/// # Errors
///
/// Returns [`so_core::SoError::InvalidInput`] if matrices are empty,
/// [`so_core::SoError::DimensionMismatch`] if shapes are incompatible or non-square,
/// [`so_core::SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`so_core::SoError::ConvergenceFailure`] if $\rho(A) \ge 1$ or the iteration fails to converge.
pub fn solve_discrete_lyapunov(a: MatRef<'_, f64>, q: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    linearspan::dense::solve_discrete_lyapunov(a, q).map_err(map_error)
}

/// Solve the discrete-time Sylvester equation $X - A X B = C$.
///
/// Uses norm-balanced Smith doubling whenever $\rho(A) \rho(B) < 1$ (quadratically
/// convergent, $O((m^3 + n^3 + m^2 n + m n^2) \log(1/\varepsilon))$). If doubling
/// does not converge (for example, when $\rho(A) \rho(B) \ge 1$ while
/// $I_{mn} - B^\top \otimes A$ remains invertible) and $m n \le 512$, falls back
/// to the exact Kronecker linear system solve.
///
/// # Errors
///
/// Returns [`so_core::SoError::InvalidInput`] for empty inputs, [`so_core::SoError::DimensionMismatch`]
/// for incompatible shapes, [`so_core::SoError::NonFiniteInput`] for non-finite entries,
/// [`so_core::SoError::SingularMatrix`] if $I - B^\top \otimes A$ is singular, or
/// [`so_core::SoError::ConvergenceFailure`] if doubling fails for systems too large for Kronecker fallback.
pub fn solve_discrete_sylvester(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    linearspan::dense::solve_discrete_sylvester(a, b, c).map_err(map_error)
}

/// Compute $(A + U C V)^{-1}$ via the Sherman–Morrison–Woodbury identity:
///
/// $$(A + U C V)^{-1} = A^{-1} - A^{-1} U \bigl(C^{-1} + V A^{-1} U\bigr)^{-1} V A^{-1}.$$
///
/// # Arguments
///
/// - `a_inv`: $n \times n$ matrix $A^{-1}$
/// - `u`: $n \times k$ matrix $U$
/// - `c_inv`: $k \times k$ matrix $C^{-1}$
/// - `v`: $k \times n$ matrix $V$
///
/// # Errors
///
/// Returns [`so_core::SoError::InvalidInput`] for empty inputs, [`so_core::SoError::DimensionMismatch`]
/// for incompatible shapes, [`so_core::SoError::NonFiniteInput`] for non-finite entries, or
/// [`so_core::SoError::SingularMatrix`] if the capacitance matrix $C^{-1} + V A^{-1} U$ is singular.
pub fn woodbury_update(
    a_inv: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    c_inv: MatRef<'_, f64>,
    v: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    linearspan::dense::woodbury_update(a_inv, u, c_inv, v).map_err(map_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LuSolver;
    use crate::reference::{diff, product};
    use crate::view::{frobenius_norm, mat_from_row_major};
    use so_core::SoError;

    #[test]
    fn kronecker_and_khatri_rao_match_definitions() {
        let a = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = mat_from_row_major(&[0.0, 5.0, 6.0, 7.0], 2, 2).unwrap();
        let kron = kronecker(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(kron.shape(), (4, 4));
        assert_eq!(kron[(0, 1)], 5.0);
        assert_eq!(kron[(1, 3)], 14.0);
        assert_eq!(kron[(3, 3)], 28.0);

        let kr = khatri_rao(a.as_ref(), b.as_ref()).unwrap();
        assert_eq!(kr.shape(), (4, 2));
        // Col 0: [1, 3] kron [0, 6] = [0, 6, 0, 18]
        assert_eq!(kr[(0, 0)], 0.0);
        assert_eq!(kr[(1, 0)], 6.0);
        assert_eq!(kr[(2, 0)], 0.0);
        assert_eq!(kr[(3, 0)], 18.0);
        // Col 1: [2, 4] kron [5, 7] = [10, 14, 20, 28]
        assert_eq!(kr[(0, 1)], 10.0);
        assert_eq!(kr[(3, 1)], 28.0);
    }

    #[test]
    fn discrete_lyapunov_residual_below_1e_12() {
        // Stable VAR(1) companion matrix (spectral radius ~ 0.85)
        let a = mat_from_row_major(
            &[
                0.7, 0.2, -0.1, //
                -0.15, 0.6, 0.2, //
                0.05, -0.1, 0.75,
            ],
            3,
            3,
        )
        .unwrap();
        let q = mat_from_row_major(
            &[
                2.0, 0.4, -0.2, //
                0.4, 1.5, 0.3, //
                -0.2, 0.3, 1.0,
            ],
            3,
            3,
        )
        .unwrap();

        let x = solve_discrete_lyapunov(a.as_ref(), q.as_ref()).unwrap();
        let res = diff(
            diff(
                x.as_ref(),
                product(
                    product(a.as_ref(), x.as_ref()).as_ref(),
                    a.as_ref().transpose(),
                )
                .as_ref(),
            )
            .as_ref(),
            q.as_ref(),
        );
        assert!(frobenius_norm(res.as_ref()).unwrap() < 1e-12);
        // Symmetric Q yields exact symmetric X.
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(x[(i, j)], x[(j, i)]);
            }
        }

        // Unstable matrix must return ConvergenceFailure.
        let unstable = mat_from_row_major(&[1.2, 0.0, 0.0, 0.5], 2, 2).unwrap();
        let eye2 = Mat::<f64>::identity(2, 2);
        assert!(matches!(
            solve_discrete_lyapunov(unstable.as_ref(), eye2.as_ref()),
            Err(SoError::ConvergenceFailure { .. })
        ));
    }

    #[test]
    fn discrete_sylvester_handles_stable_and_general_cases() {
        let a = mat_from_row_major(&[0.5, 0.2, -0.1, 0.4], 2, 2).unwrap();
        let b = mat_from_row_major(&[0.6, -0.2, 0.1, 0.3, 0.0, 0.1, -0.1, 0.2, 0.5], 3, 3).unwrap();
        let c = mat_from_row_major(&[1.0, -2.0, 3.0, 0.5, 1.5, -1.0], 2, 3).unwrap();

        let x = solve_discrete_sylvester(a.as_ref(), b.as_ref(), c.as_ref()).unwrap();
        let res = diff(
            diff(
                x.as_ref(),
                product(product(a.as_ref(), x.as_ref()).as_ref(), b.as_ref()).as_ref(),
            )
            .as_ref(),
            c.as_ref(),
        );
        assert!(frobenius_norm(res.as_ref()).unwrap() < 1e-12);

        // Unbalanced norms (||A|| > 1, ||B|| << 1, product < 1)
        let a_big = mat_from_row_major(&[4.0, 1.0, 0.0, 3.0], 2, 2).unwrap();
        let b_small = mat_from_row_major(&[0.1, 0.02, -0.01, 0.08], 2, 2).unwrap();
        let c2 = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let x2 = solve_discrete_sylvester(a_big.as_ref(), b_small.as_ref(), c2.as_ref()).unwrap();
        let res2 = diff(
            diff(
                x2.as_ref(),
                product(
                    product(a_big.as_ref(), x2.as_ref()).as_ref(),
                    b_small.as_ref(),
                )
                .as_ref(),
            )
            .as_ref(),
            c2.as_ref(),
        );
        assert!(frobenius_norm(res2.as_ref()).unwrap() < 1e-12);

        // Non-contractive fallback (rho(A)*rho(B) > 1, yet I - B^T kron A invertible)
        let a_exp = mat_from_row_major(&[2.0, 0.1, 0.0, 1.5], 2, 2).unwrap();
        let b_exp = mat_from_row_major(&[1.2, 0.0, 0.2, 1.3], 2, 2).unwrap();
        let x3 = solve_discrete_sylvester(a_exp.as_ref(), b_exp.as_ref(), c2.as_ref()).unwrap();
        let res3 = diff(
            diff(
                x3.as_ref(),
                product(
                    product(a_exp.as_ref(), x3.as_ref()).as_ref(),
                    b_exp.as_ref(),
                )
                .as_ref(),
            )
            .as_ref(),
            c2.as_ref(),
        );
        assert!(frobenius_norm(res3.as_ref()).unwrap() < 1e-12);
    }

    #[test]
    fn woodbury_update_matches_direct_inversion() {
        let a = mat_from_row_major(
            &[
                5.0, 1.0, 0.0, 0.5, //
                1.0, 4.0, -0.5, 0.0, //
                0.0, -0.5, 3.0, 1.0, //
                0.5, 0.0, 1.0, 6.0,
            ],
            4,
            4,
        )
        .unwrap();
        let u = mat_from_row_major(&[1.0, 0.0, 0.5, -1.0, 0.2, 0.8, -0.3, 0.4], 4, 2).unwrap();
        let c = mat_from_row_major(&[2.0, 0.5, 0.5, 1.5], 2, 2).unwrap();
        let v = mat_from_row_major(&[0.3, -0.2, 1.0, 0.4, -0.5, 0.7, 0.1, 0.9], 2, 4).unwrap();

        let a_inv = LuSolver::factor(a.as_ref()).unwrap().inverse().unwrap();
        let c_inv = LuSolver::factor(c.as_ref()).unwrap().inverse().unwrap();

        let updated_inv =
            woodbury_update(a_inv.as_ref(), u.as_ref(), c_inv.as_ref(), v.as_ref()).unwrap();
        let upd = product(product(u.as_ref(), c.as_ref()).as_ref(), v.as_ref());
        let direct = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] + upd[(i, j)]);
        let direct_inv = LuSolver::factor(direct.as_ref())
            .unwrap()
            .inverse()
            .unwrap();

        assert!(
            frobenius_norm(diff(updated_inv.as_ref(), direct_inv.as_ref()).as_ref()).unwrap()
                < 1e-12
        );
    }
}
