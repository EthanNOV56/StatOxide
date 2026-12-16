//! Matrix products (Kronecker, Khatri–Rao), discrete Lyapunov/Sylvester solvers,
//! and Sherman–Morrison–Woodbury low-rank inverse updates.

use faer::linalg::matmul::matmul;
use faer::{Accum, Col, Mat, MatRef};
use so_core::{SoError, SoResult};

use crate::auto_gemm_par;
use crate::decomp::LuSolver;
use crate::view::{symmetrize_in_place, validate_finite_mat};

const MAX_DOUBLING_ITER: usize = 100;
const MAX_KRON_FALLBACK_DIM: usize = 512;

/// Compute the Kronecker product $A \otimes B$.
///
/// For $A \in \mathbb{R}^{m_1 \times n_1}$ and $B \in \mathbb{R}^{m_2 \times n_2}$,
/// returns the $(m_1 m_2) \times (n_1 n_2)$ block matrix with $(i, j)$-th block
/// $A_{ij} B$.
#[must_use]
pub fn kronecker(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    a.kron(b)
}

/// Compute the column-wise Kronecker (Khatri–Rao) product $A \odot B$.
///
/// For $A \in \mathbb{R}^{m_1 \times k}$ and $B \in \mathbb{R}^{m_2 \times k}$,
/// column $j$ of the returned $(m_1 m_2) \times k$ matrix is $A_{:, j} \otimes B_{:, j}$.
///
/// # Errors
///
/// Returns [`SoError::DimensionMismatch`] if `a.ncols() != b.ncols()`, or
/// [`SoError::InvalidInput`] if `a.nrows() * b.nrows()` overflows `usize`.
pub fn khatri_rao(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    if a.ncols() != b.ncols() {
        return Err(SoError::DimensionMismatch {
            context: "khatri_rao column count".to_owned(),
            expected: a.ncols(),
            actual: b.ncols(),
        });
    }
    let m1 = a.nrows();
    let m2 = b.nrows();
    let k = a.ncols();
    let out_rows = m1.checked_mul(m2).ok_or_else(|| {
        SoError::InvalidInput(format!(
            "khatri_rao output rows ({m1} * {m2}) overflow usize"
        ))
    })?;

    let mut out = Mat::<f64>::zeros(out_rows, k);
    for j in 0..k {
        for i1 in 0..m1 {
            let a_val = a[(i1, j)];
            let row_base = i1 * m2;
            for i2 in 0..m2 {
                out[(row_base + i2, j)] = a_val * b[(i2, j)];
            }
        }
    }
    Ok(out)
}

fn is_approximately_symmetric(m: MatRef<'_, f64>) -> bool {
    let n = m.nrows();
    if n != m.ncols() {
        return false;
    }
    let scale = m.norm_l2().max(1.0);
    let tol = 1e-13 * scale;
    for j in 0..n {
        for i in (j + 1)..n {
            if (m[(i, j)] - m[(j, i)]).abs() > tol {
                return false;
            }
        }
    }
    true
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
/// Returns [`SoError::InvalidInput`] if matrices are empty,
/// [`SoError::DimensionMismatch`] if shapes are incompatible or non-square,
/// [`SoError::NonFiniteInput`] if any entry is non-finite, or
/// [`SoError::ConvergenceFailure`] if $\rho(A) \ge 1$ or the iteration fails to converge.
pub fn solve_discrete_lyapunov(a: MatRef<'_, f64>, q: MatRef<'_, f64>) -> SoResult<Mat<f64>> {
    let n = a.nrows();
    if n == 0 || a.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "solve_discrete_lyapunov: input matrices must be non-empty".to_owned(),
        ));
    }
    if a.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_lyapunov A (must be square)".to_owned(),
            expected: n,
            actual: a.ncols(),
        });
    }
    if q.nrows() != n || q.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_lyapunov Q shape".to_owned(),
            expected: n,
            actual: if q.nrows() != n { q.nrows() } else { q.ncols() },
        });
    }
    validate_finite_mat("a", a)?;
    validate_finite_mat("q", q)?;

    let q_sym = is_approximately_symmetric(q);
    let par = auto_gemm_par(n, n, n);

    let mut a_cur = a.to_owned();
    let mut a_next = Mat::<f64>::zeros(n, n);
    let mut x = q.to_owned();
    let mut tmp = Mat::<f64>::zeros(n, n);
    let mut delta = Mat::<f64>::zeros(n, n);

    for iter in 0..MAX_DOUBLING_ITER {
        matmul(
            tmp.as_mut(),
            Accum::Replace,
            a_cur.as_ref(),
            x.as_ref(),
            1.0,
            par,
        );
        matmul(
            delta.as_mut(),
            Accum::Replace,
            tmp.as_ref(),
            a_cur.as_ref().transpose(),
            1.0,
            par,
        );
        for j in 0..n {
            for i in 0..n {
                x[(i, j)] += delta[(i, j)];
            }
        }
        matmul(
            a_next.as_mut(),
            Accum::Replace,
            a_cur.as_ref(),
            a_cur.as_ref(),
            1.0,
            par,
        );

        if !x.as_ref().is_all_finite() || !a_next.as_ref().is_all_finite() {
            return Err(SoError::ConvergenceFailure {
                algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
                iterations: iter + 1,
                detail: "iteration diverged (spectral radius of A is >= 1)".to_owned(),
            });
        }

        let delta_norm = delta.as_ref().norm_l2();
        let x_norm = x.as_ref().norm_l2();
        let a_norm = a_next.as_ref().norm_l2();

        std::mem::swap(&mut a_cur, &mut a_next);

        if delta_norm <= 1e-14 * x_norm.max(1.0) && a_norm <= 1e-13 {
            if q_sym {
                symmetrize_in_place(&mut x);
            }
            return Ok(x);
        }
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "discrete Lyapunov (Smith doubling)".to_owned(),
        iterations: MAX_DOUBLING_ITER,
        detail: "exceeded maximum doubling iterations (matrix A may not be Schur-stable)"
            .to_owned(),
    })
}

fn solve_discrete_sylvester_kronecker(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    let m = a.nrows();
    let n = b.nrows();
    let mn = m * n;
    let bt_kron_a = kronecker(b.transpose(), a);
    let mut sys = Mat::<f64>::zeros(mn, mn);
    for j in 0..mn {
        for i in 0..mn {
            let eye = if i == j { 1.0 } else { 0.0 };
            sys[(i, j)] = eye - bt_kron_a[(i, j)];
        }
    }

    let rhs = Col::from_fn(mn, |idx| c[(idx % m, idx / m)]);
    let lu = LuSolver::factor(sys.as_ref())?;
    let sol = lu.solve(rhs.as_ref())?;
    Ok(Mat::from_fn(m, n, |i, j| sol[j * m + i]))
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
/// Returns [`SoError::InvalidInput`] for empty inputs, [`SoError::DimensionMismatch`]
/// for incompatible shapes, [`SoError::NonFiniteInput`] for non-finite entries,
/// [`SoError::SingularMatrix`] if $I - B^\top \otimes A$ is singular, or
/// [`SoError::ConvergenceFailure`] if doubling fails for systems too large for Kronecker fallback.
pub fn solve_discrete_sylvester(
    a: MatRef<'_, f64>,
    b: MatRef<'_, f64>,
    c: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    let m = a.nrows();
    let n = b.nrows();
    if m == 0 || a.ncols() == 0 || n == 0 || b.ncols() == 0 {
        return Err(SoError::InvalidInput(
            "solve_discrete_sylvester: input matrices must be non-empty".to_owned(),
        ));
    }
    if a.ncols() != m {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_sylvester A (must be square)".to_owned(),
            expected: m,
            actual: a.ncols(),
        });
    }
    if b.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_sylvester B (must be square)".to_owned(),
            expected: n,
            actual: b.ncols(),
        });
    }
    if c.nrows() != m {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_sylvester C rows".to_owned(),
            expected: m,
            actual: c.nrows(),
        });
    }
    if c.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "solve_discrete_sylvester C cols".to_owned(),
            expected: n,
            actual: c.ncols(),
        });
    }
    validate_finite_mat("a", a)?;
    validate_finite_mat("b", b)?;
    validate_finite_mat("c", c)?;

    let par = auto_gemm_par(m.max(n), m.max(n), m.max(n));
    let mut a_cur = a.to_owned();
    let mut b_cur = b.to_owned();
    let mut a_next = Mat::<f64>::zeros(m, m);
    let mut b_next = Mat::<f64>::zeros(n, n);
    let mut x = c.to_owned();
    let mut tmp = Mat::<f64>::zeros(m, n);
    let mut delta = Mat::<f64>::zeros(m, n);

    for _iter in 0..MAX_DOUBLING_ITER {
        matmul(
            tmp.as_mut(),
            Accum::Replace,
            a_cur.as_ref(),
            x.as_ref(),
            1.0,
            par,
        );
        matmul(
            delta.as_mut(),
            Accum::Replace,
            tmp.as_ref(),
            b_cur.as_ref(),
            1.0,
            par,
        );
        for j in 0..n {
            for i in 0..m {
                x[(i, j)] += delta[(i, j)];
            }
        }
        matmul(
            a_next.as_mut(),
            Accum::Replace,
            a_cur.as_ref(),
            a_cur.as_ref(),
            1.0,
            par,
        );
        matmul(
            b_next.as_mut(),
            Accum::Replace,
            b_cur.as_ref(),
            b_cur.as_ref(),
            1.0,
            par,
        );

        let na = a_next.as_ref().norm_l2();
        let nb = b_next.as_ref().norm_l2();
        if !x.as_ref().is_all_finite() || !na.is_finite() || !nb.is_finite() {
            break;
        }
        if na > 0.0 && nb > 0.0 {
            let scale = (nb / na).sqrt();
            let inv_scale = 1.0 / scale;
            for j in 0..m {
                for i in 0..m {
                    a_next[(i, j)] *= scale;
                }
            }
            for j in 0..n {
                for i in 0..n {
                    b_next[(i, j)] *= inv_scale;
                }
            }
        }

        let delta_norm = delta.as_ref().norm_l2();
        let x_norm = x.as_ref().norm_l2();
        let prod_norm = (na * nb).sqrt();

        std::mem::swap(&mut a_cur, &mut a_next);
        std::mem::swap(&mut b_cur, &mut b_next);

        if delta_norm <= 1e-14 * x_norm.max(1.0) && prod_norm <= 1e-13 {
            return Ok(x);
        }
    }

    if m.saturating_mul(n) <= MAX_KRON_FALLBACK_DIM {
        return solve_discrete_sylvester_kronecker(a, b, c);
    }

    Err(SoError::ConvergenceFailure {
        algorithm: "discrete Sylvester (Smith doubling)".to_owned(),
        iterations: MAX_DOUBLING_ITER,
        detail: "doubling did not converge and system exceeds Kronecker fallback limit".to_owned(),
    })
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
/// Returns [`SoError::InvalidInput`] for empty inputs, [`SoError::DimensionMismatch`]
/// for incompatible shapes, [`SoError::NonFiniteInput`] for non-finite entries, or
/// [`SoError::SingularMatrix`] if the capacitance matrix $C^{-1} + V A^{-1} U$ is singular.
pub fn woodbury_update(
    a_inv: MatRef<'_, f64>,
    u: MatRef<'_, f64>,
    c_inv: MatRef<'_, f64>,
    v: MatRef<'_, f64>,
) -> SoResult<Mat<f64>> {
    let n = a_inv.nrows();
    let k = u.ncols();
    if n == 0 || a_inv.ncols() == 0 || k == 0 {
        return Err(SoError::InvalidInput(
            "woodbury_update: matrices must be non-empty".to_owned(),
        ));
    }
    if a_inv.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "woodbury_update a_inv (must be square)".to_owned(),
            expected: n,
            actual: a_inv.ncols(),
        });
    }
    if u.nrows() != n {
        return Err(SoError::DimensionMismatch {
            context: "woodbury_update u rows".to_owned(),
            expected: n,
            actual: u.nrows(),
        });
    }
    if c_inv.nrows() != k || c_inv.ncols() != k {
        return Err(SoError::DimensionMismatch {
            context: "woodbury_update c_inv shape".to_owned(),
            expected: k,
            actual: if c_inv.nrows() != k {
                c_inv.nrows()
            } else {
                c_inv.ncols()
            },
        });
    }
    if v.nrows() != k {
        return Err(SoError::DimensionMismatch {
            context: "woodbury_update v rows".to_owned(),
            expected: k,
            actual: v.nrows(),
        });
    }
    if v.ncols() != n {
        return Err(SoError::DimensionMismatch {
            context: "woodbury_update v cols".to_owned(),
            expected: n,
            actual: v.ncols(),
        });
    }

    validate_finite_mat("a_inv", a_inv)?;
    validate_finite_mat("u", u)?;
    validate_finite_mat("c_inv", c_inv)?;
    validate_finite_mat("v", v)?;

    let par = auto_gemm_par(n, n, k);

    let mut a_inv_u = Mat::<f64>::zeros(n, k);
    matmul(a_inv_u.as_mut(), Accum::Replace, a_inv, u, 1.0, par);

    let mut v_a_inv = Mat::<f64>::zeros(k, n);
    matmul(v_a_inv.as_mut(), Accum::Replace, v, a_inv, 1.0, par);

    let mut cap = c_inv.to_owned();
    matmul(cap.as_mut(), Accum::Add, v, a_inv_u.as_ref(), 1.0, par);

    let lu = LuSolver::factor(cap.as_ref())?;
    let solved = lu.solve_mat(v_a_inv.as_ref())?;

    let mut out = a_inv.to_owned();
    matmul(
        out.as_mut(),
        Accum::Add,
        a_inv_u.as_ref(),
        solved.as_ref(),
        -1.0,
        par,
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::{frobenius_norm, mat_from_row_major};

    #[test]
    fn kronecker_and_khatri_rao_match_definitions() {
        let a = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let b = mat_from_row_major(&[0.0, 5.0, 6.0, 7.0], 2, 2).unwrap();
        let kron = kronecker(a.as_ref(), b.as_ref());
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
        let res = &x - (&a * &x * a.as_ref().transpose()) - &q;
        assert!(frobenius_norm(res.as_ref()) < 1e-12);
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
        let res = &x - (&a * &x * &b) - &c;
        assert!(frobenius_norm(res.as_ref()) < 1e-12);

        // Unbalanced norms (||A|| > 1, ||B|| << 1, product < 1)
        let a_big = mat_from_row_major(&[4.0, 1.0, 0.0, 3.0], 2, 2).unwrap();
        let b_small = mat_from_row_major(&[0.1, 0.02, -0.01, 0.08], 2, 2).unwrap();
        let c2 = mat_from_row_major(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let x2 = solve_discrete_sylvester(a_big.as_ref(), b_small.as_ref(), c2.as_ref()).unwrap();
        let res2 = &x2 - (&a_big * &x2 * &b_small) - &c2;
        assert!(frobenius_norm(res2.as_ref()) < 1e-12);

        // Non-contractive fallback (rho(A)*rho(B) > 1, yet I - B^T kron A invertible)
        let a_exp = mat_from_row_major(&[2.0, 0.1, 0.0, 1.5], 2, 2).unwrap();
        let b_exp = mat_from_row_major(&[1.2, 0.0, 0.2, 1.3], 2, 2).unwrap();
        let x3 = solve_discrete_sylvester(a_exp.as_ref(), b_exp.as_ref(), c2.as_ref()).unwrap();
        let res3 = &x3 - (&a_exp * &x3 * &b_exp) - &c2;
        assert!(frobenius_norm(res3.as_ref()) < 1e-12);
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

        let a_inv = LuSolver::factor(a.as_ref()).unwrap().inverse();
        let c_inv = LuSolver::factor(c.as_ref()).unwrap().inverse();

        let updated_inv =
            woodbury_update(a_inv.as_ref(), u.as_ref(), c_inv.as_ref(), v.as_ref()).unwrap();
        let direct = &a + &u * &c * &v;
        let direct_inv = LuSolver::factor(direct.as_ref()).unwrap().inverse();

        assert!(frobenius_norm((&updated_inv - &direct_inv).as_ref()) < 1e-12);
    }
}
