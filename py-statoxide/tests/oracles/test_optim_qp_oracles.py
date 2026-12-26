"""Live external oracle tests for `solve_woodbury_admm_qp` and `solve_log_barrier_qp`.

Validates:
- `statoxide.optim.solve_woodbury_admm_qp` against an independent epigraph-split
  `clarabel` conic QP oracle across Woodbury (P <= N/2) and dense Cholesky (P > N/2)
  regimes, both RowMajor (C-order) and ColMajor (F-order) layouts, scaling/permutation
  invariances, warm-start speedup, and Farkas/L1-recession infeasibility certificates.
- `statoxide.optim.solve_log_barrier_qp` against an independent unconstrained log-space
  `scipy.optimize.minimize(..., method="trust-ncg")` oracle and 50-digit `mpmath`
  analytical formulas across well-conditioned SPD, high-correlation, singular PSD
  all-ones, and mixed extreme `2^±400` scaling regimes.
"""

from __future__ import annotations

import clarabel
import mpmath as mp
import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sp

import statoxide as so

pytestmark = pytest.mark.oracle


# ============================================================================
# Independent External Oracles (Zero Shared Solver / Splitting Logic)
# ============================================================================


def ref_woodbury_qp_clarabel(
    d_q: np.ndarray,
    b_mat: np.ndarray | None,
    gamma: float,
    c: np.ndarray,
    lam_vec: np.ndarray,
    x0: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    a_mat: np.ndarray | None = None,
    a_lo: np.ndarray | None = None,
    a_hi: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    n = len(d_q)
    q_dense = np.diag(d_q) + (
        gamma * (b_mat.T @ b_mat)
        if b_mat is not None and b_mat.shape[0] > 0 and gamma > 0.0
        else 0.0
    )
    p_mat = sp.block_diag([sp.triu(q_dense), sp.csc_matrix((2 * n, 2 * n))], format="csc")
    q_vec = np.concatenate([c, lam_vec, lam_vec])

    # Equalities: x - u^+ + u^- = x0
    rows = [np.hstack([np.eye(n), -np.eye(n), np.eye(n)])]
    rhs = [x0.copy()]
    cones: list[object] = [clarabel.ZeroConeT(n)]

    ineq_rows = [np.hstack([np.zeros((2 * n, n)), -np.eye(2 * n)])]
    ineq_rhs = [np.zeros(2 * n)]
    for i in range(n):
        if np.isfinite(ub[i]):
            r = np.zeros(3 * n)
            r[i] = 1.0
            ineq_rows.append(r[None, :])
            ineq_rhs.append(np.array([ub[i]]))
        if np.isfinite(lb[i]):
            r = np.zeros(3 * n)
            r[i] = -1.0
            ineq_rows.append(r[None, :])
            ineq_rhs.append(np.array([-lb[i]]))

    if a_mat is not None and a_mat.shape[0] > 0:
        pad = np.zeros((1, 2 * n))
        for r_idx in range(a_mat.shape[0]):
            lo = -np.inf if a_lo is None else float(a_lo[r_idx])
            hi = np.inf if a_hi is None else float(a_hi[r_idx])
            ar = np.hstack([a_mat[r_idx : r_idx + 1], pad])
            if lo == hi and np.isfinite(lo):
                rows.append(ar)
                rhs.append(np.array([lo]))
                cones.append(clarabel.ZeroConeT(1))
            else:
                if np.isfinite(hi):
                    ineq_rows.append(ar)
                    ineq_rhs.append(np.array([hi]))
                if np.isfinite(lo):
                    ineq_rows.append(-ar)
                    ineq_rhs.append(np.array([-lo]))

    rows.append(np.vstack(ineq_rows))
    rhs.append(np.concatenate(ineq_rhs))
    cones.append(clarabel.NonnegativeConeT(len(rhs[-1])))

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = 1e-13
    settings.tol_gap_rel = 1e-13
    settings.tol_feas = 1e-13
    sol = clarabel.DefaultSolver(
        p_mat, q_vec, sp.csc_matrix(np.vstack(rows)), np.concatenate(rhs), cones, settings
    ).solve()
    assert str(sol.status).endswith("Solved"), f"Clarabel failed: {sol.status}"
    x_star = np.asarray(sol.x[:n], dtype=np.float64)
    obj = float(0.5 * x_star @ q_dense @ x_star + c @ x_star + np.sum(lam_vec * np.abs(x_star - x0)))
    return x_star, obj


def ref_log_barrier_qp_scipy(
    q: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z0 = 0.5 * np.log(b / np.diag(q))

    def obj(z: np.ndarray) -> float:
        y = np.exp(z)
        return float(0.5 * y @ (q @ y) - b @ z)

    def grad(z: np.ndarray) -> np.ndarray:
        y = np.exp(z)
        return y * (q @ y) - b

    def hess(z: np.ndarray) -> np.ndarray:
        y = np.exp(z)
        qy = q @ y
        return (y[:, None] * q * y[None, :]) + np.diag(y * qy)

    res = sopt.minimize(
        obj, z0, method="trust-ncg", jac=grad, hess=hess, options={"gtol": 1e-8, "maxiter": 500}
    )
    assert res.success, f"SciPy trust-ncg failed: {res.message}"
    root = sopt.root(grad, res.x, jac=hess, method="hybr", tol=1e-13)
    assert float(np.max(np.abs(grad(root.x)))) <= 1e-13 * max(1.0, float(np.sum(b)))
    y = np.exp(root.x)
    w = y / np.sum(y)
    qw = q @ w
    contrib = (w * qw) / (w @ qw)
    return y, w, contrib


# ============================================================================
# Part 1: solve_woodbury_admm_qp Oracles
# ============================================================================


@pytest.mark.parametrize(("n", "k", "m"), [(16, 2, 2), (8, 4, 4), (10, 0, 2), (10, 2, 0)])
def test_woodbury_admm_qp_vs_clarabel_crossover_and_layouts(n: int, k: int, m: int) -> None:
    rng = np.random.default_rng(20261600 + n * 100 + k * 10 + m)
    d_q = 0.4 + 0.15 * np.arange(n, dtype=np.float64)
    b_c = (
        np.ascontiguousarray(0.35 * rng.standard_normal((k, n)), dtype=np.float64)
        if k > 0
        else None
    )
    b_f = np.asfortranarray(b_c) if b_c is not None else None
    gamma = 1.4
    c = rng.standard_normal(n)
    lam_vec = 0.08 * (1.0 + 0.1 * np.arange(n, dtype=np.float64))
    x0 = 0.05 * np.arange(n, dtype=np.float64)
    lb = np.full(n, -0.2, dtype=np.float64)
    ub = np.full(n, 0.75, dtype=np.float64)

    if m > 0:
        a_c = np.ascontiguousarray(0.4 * rng.standard_normal((m, n)), dtype=np.float64)
        a_c[0, :] = 1.0
        a_f = np.asfortranarray(a_c)
        a_lo = np.full(m, -0.35, dtype=np.float64)
        a_hi = np.full(m, 0.35, dtype=np.float64)
        a_lo[0] = 1.0
        a_hi[0] = 1.0
    else:
        a_c = None
        a_f = None
        a_lo = None
        a_hi = None

    x_ref, obj_ref = ref_woodbury_qp_clarabel(
        d_q, b_c, gamma, c, lam_vec, x0, lb, ub, a_c, a_lo, a_hi
    )

    res_c = so.optim.solve_woodbury_admm_qp(
        d_q,
        c,
        low_rank_b=b_c,
        gamma=gamma,
        l1_weight=lam_vec,
        l1_center=x0,
        lb=lb,
        ub=ub,
        a_mat=a_c,
        a_lo=a_lo,
        a_hi=a_hi,
        tol=1e-8,
        max_iter=2500,
    )
    res_f = so.optim.solve_woodbury_admm_qp(
        d_q,
        c,
        low_rank_b=b_f,
        gamma=gamma,
        l1_weight=lam_vec,
        l1_center=x0,
        lb=lb,
        ub=ub,
        a_mat=a_f,
        a_lo=a_lo,
        a_hi=a_hi,
        tol=1e-8,
        max_iter=2500,
    )

    assert res_c["converged"] is True
    assert res_c["status"] == "converged"
    assert res_f["converged"] is True
    assert res_c["max_constraint_violation"] <= 1e-6

    np.testing.assert_allclose(res_c["x"], res_f["x"], rtol=1e-12, atol=1e-12)
    rel_obj = abs(res_c["objective"] - obj_ref) / max(1.0, abs(obj_ref))
    assert rel_obj <= 1e-6, f"relative objective gap {rel_obj:.3e}"
    assert np.max(np.abs(res_c["x"] - x_ref)) <= 1e-6


def test_woodbury_admm_qp_rank_deficient_dq_zero_and_invariances() -> None:
    rng = np.random.default_rng(20261699)
    n = 8
    d_q = np.zeros(n, dtype=np.float64)
    b_base = 0.5 * rng.standard_normal((2, n))
    # Duplicate row in B and duplicate/zero/vacuous rows in A
    b_mat = np.vstack([b_base, b_base[0:1], np.zeros((1, n))])
    c = rng.standard_normal(n) * 0.3
    x0 = np.zeros(n, dtype=np.float64)
    lb = np.zeros(n, dtype=np.float64)
    ub = np.full(n, 0.5, dtype=np.float64)
    a_base = np.vstack([np.ones((1, n)), rng.standard_normal((1, n)) * 0.4])
    a_mat = np.vstack([a_base, a_base[0:1], np.zeros((1, n)), rng.standard_normal((1, n))])
    a_lo = np.array([1.0, -0.2, 1.0, -1.0, -np.inf])
    a_hi = np.array([1.0, 0.2, 1.0, 1.0, np.inf])

    _x_ref, obj_ref = ref_woodbury_qp_clarabel(
        d_q, b_mat, 1.0, c, np.full(n, 0.02), x0, lb, ub, a_base, a_lo[:2], a_hi[:2]
    )
    res = so.optim.solve_woodbury_admm_qp(
        d_q,
        c,
        low_rank_b=b_mat,
        gamma=1.0,
        l1_weight=0.02,
        lb=lb,
        ub=ub,
        a_mat=a_mat,
        a_lo=a_lo,
        a_hi=a_hi,
        tol=1e-8,
        max_iter=3000,
    )
    assert res["converged"] is True
    assert res["max_constraint_violation"] <= 1e-6
    rel_obj = abs(res["objective"] - obj_ref) / max(1.0, abs(obj_ref))
    assert rel_obj <= 1e-6

    # Scaling & permutation invariances on strictly convex instance
    d_strict = np.linspace(0.5, 1.9, n)
    base = so.optim.solve_woodbury_admm_qp(
        d_strict,
        c,
        low_rank_b=b_base,
        gamma=1.0,
        l1_weight=0.04,
        lb=lb,
        ub=ub,
        a_mat=a_base,
        a_lo=a_lo[:2],
        a_hi=a_hi[:2],
        tol=1e-8,
        max_iter=2500,
    )
    assert base["converged"] is True

    # Row scaling by [1e-6, 1e6]
    scales = np.array([1e-6, 1e6])
    res_rs = so.optim.solve_woodbury_admm_qp(
        d_strict,
        c,
        low_rank_b=b_base,
        gamma=1.0,
        l1_weight=0.04,
        lb=lb,
        ub=ub,
        a_mat=a_base * scales[:, None],
        a_lo=a_lo[:2] * scales,
        a_hi=a_hi[:2] * scales,
        tol=1e-8,
        max_iter=2500,
    )
    assert res_rs["converged"] is True
    assert np.max(np.abs(res_rs["x"] - base["x"])) <= 1e-6

    # Objective scaling by kappa in {1e-6, 1e6}
    for kappa in (1e-6, 1e6):
        res_k = so.optim.solve_woodbury_admm_qp(
            d_strict * kappa,
            c * kappa,
            low_rank_b=b_base,
            gamma=1.0 * kappa,
            l1_weight=0.04 * kappa,
            lb=lb,
            ub=ub,
            a_mat=a_base,
            a_lo=a_lo[:2],
            a_hi=a_hi[:2],
            tol=1e-8,
            max_iter=2500,
        )
        assert res_k["converged"] is True
        assert np.max(np.abs(res_k["x"] - base["x"])) <= 1e-6
        assert abs(res_k["objective"] - kappa * base["objective"]) <= 1e-5 * max(
            1e-12, abs(kappa * base["objective"])
        )

    # Coordinate permutation invariance
    perm = np.array([5, 1, 7, 0, 3, 6, 2, 4])
    res_p = so.optim.solve_woodbury_admm_qp(
        d_strict[perm],
        c[perm],
        low_rank_b=b_base[:, perm],
        gamma=1.0,
        l1_weight=0.04,
        lb=lb[perm],
        ub=ub[perm],
        a_mat=a_base[:, perm],
        a_lo=a_lo[:2],
        a_hi=a_hi[:2],
        tol=1e-8,
        max_iter=2500,
    )
    assert res_p["converged"] is True
    assert np.max(np.abs(res_p["x"] - base["x"][perm])) <= 1e-7


def test_woodbury_admm_qp_warm_start_and_negative_traps() -> None:
    rng = np.random.default_rng(1642)
    n, k = 36, 4
    d_q = 0.02 + 0.005 * np.arange(n, dtype=np.float64)
    b_mat = 0.45 * rng.standard_normal((k, n))
    a_mat = np.vstack([np.ones((1, n)), np.linspace(-0.5, 0.5, n)[None, :]])
    a_lo = np.array([1.0, -0.05])
    a_hi = np.array([1.0, 0.05])
    lb = np.zeros(n)
    ub = np.full(n, 0.14)
    c = 0.4 * rng.standard_normal(n)

    ws = None
    cold_iters = 0
    warm_iters = 0
    for step in range(10):
        if step > 0:
            c = c + 2e-4 * rng.standard_normal(n)
        r_cold = so.optim.solve_woodbury_admm_qp(
            d_q, c, low_rank_b=b_mat, gamma=1.0, l1_weight=0.01, lb=lb, ub=ub,
            a_mat=a_mat, a_lo=a_lo, a_hi=a_hi, tol=1e-7, max_iter=2000,
        )
        r_warm = so.optim.solve_woodbury_admm_qp(
            d_q, c, low_rank_b=b_mat, gamma=1.0, l1_weight=0.01, lb=lb, ub=ub,
            a_mat=a_mat, a_lo=a_lo, a_hi=a_hi, tol=1e-7, max_iter=2000, warm_start=ws,
        )
        assert r_cold["converged"] and r_warm["converged"]
        ws = r_warm["warm_start"]
        assert ws is not None
        if step > 0:
            cold_iters += r_cold["iterations"]
            warm_iters += r_warm["iterations"]

    assert warm_iters * 2 < cold_iters, f"warm={warm_iters} vs cold={cold_iters}"

    # Re-solving identical problem with warm start converges in 0 iterations.
    r_zero = so.optim.solve_woodbury_admm_qp(
        d_q, c, low_rank_b=b_mat, gamma=1.0, l1_weight=0.01, lb=lb, ub=ub,
        a_mat=a_mat, a_lo=a_lo, a_hi=a_hi, tol=1e-7, max_iter=2000, warm_start=ws,
    )
    assert r_zero["converged"] is True
    assert r_zero["iterations"] == 0

    # Trap (a): coercive L1 min_{x in R} -0.5 x + 1.0 |x| -> x* = 0 (NOT dual_infeasible)
    res_coercive = so.optim.solve_woodbury_admm_qp(
        [0.0], [-0.5], l1_weight=1.0, lb=[-np.inf], ub=[np.inf]
    )
    assert res_coercive["status"] == "converged"
    assert abs(res_coercive["x"][0]) <= 1e-14

    # Trap (b): unbounded L1 min_{x >= 0} -0.5 x + 0.2 |x| -> dual_infeasible
    res_unb = so.optim.solve_woodbury_admm_qp(
        [0.0], [-0.5], l1_weight=0.2, lb=[0.0], ub=[np.inf]
    )
    assert res_unb["status"] == "dual_infeasible"
    assert res_unb["converged"] is False
    assert res_unb["warm_start"] is None

    # Trap (c): infeasible polyhedron x in [0, 1]^2, x1 + x2 >= 2.5 -> primal_infeasible
    res_inf = so.optim.solve_woodbury_admm_qp(
        [1.0, 1.0], [0.0, 0.0], lb=[0.0, 0.0], ub=[1.0, 1.0], a_mat=[[1.0, 1.0]], a_lo=[2.5]
    )
    assert res_inf["status"] == "primal_infeasible"
    assert res_inf["converged"] is False

    # Trap (d): zero row with [1, 2] -> primal_infeasible
    res_zero = so.optim.solve_woodbury_admm_qp(
        [1.0, 1.0], [0.0, 0.0], lb=[0.0, 0.0], ub=[1.0, 1.0],
        a_mat=[[0.0, 0.0]], a_lo=[1.0], a_hi=[2.0],
    )
    assert res_zero["status"] == "primal_infeasible"

    # Trap (e): invalid inputs raise StatOxideError / TypeError (incl. S1/S5 regressions)
    with pytest.raises(so.StatOxideError):
        so.optim.solve_woodbury_admm_qp([-1.0], [0.0])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_woodbury_admm_qp([1.0], [0.0], lb=[2.0], ub=[1.0])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_woodbury_admm_qp([np.nan], [0.0])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_woodbury_admm_qp([1.0], [0.0], a_lo=[0.0])
    with pytest.raises(TypeError):
        so.optim.solve_woodbury_admm_qp([1.0, 1.0], [0.0, 0.0], l1_weight=True)
    with pytest.raises(TypeError):
        so.optim.solve_woodbury_admm_qp([1.0, 1.0], [0.0, 0.0], lb=False)
    with pytest.raises(so.StatOxideError):
        so.optim.solve_woodbury_admm_qp([1.0, 1.0], [0.0, 0.0], l1_weight=np.array([0.5]))

    # S1 regression: subnormal curvature in separable fast-path clamps to active ub = 1.0
    res_sub = so.optim.solve_woodbury_admm_qp(
        [1e-310], [-10.0], l1_weight=1.0, lb=[0.0], ub=[1.0]
    )
    assert res_sub["status"] == "converged"
    assert abs(res_sub["x"][0] - 1.0) <= 1e-15
    assert abs(res_sub["objective"] - (-9.0)) <= 1e-12


# ============================================================================
# Part 2: solve_log_barrier_qp Oracles
# ============================================================================


def test_log_barrier_qp_vs_scipy_spd_high_corr_psd_and_layouts() -> None:
    rng = np.random.default_rng(20261801)
    a = rng.standard_normal((8, 6))
    q_spd = a.T @ a + 0.3 * np.eye(6)
    q_spd = 0.5 * (q_spd + q_spd.T)
    b_spd = np.array([0.5, 1.2, 0.8, 2.5, 0.3, 1.7], dtype=np.float64)
    b_bar = b_spd / np.sum(b_spd)

    y_ref, w_ref, _ = ref_log_barrier_qp_scipy(q_spd, b_spd)
    for q_in in (np.ascontiguousarray(q_spd), np.asfortranarray(q_spd)):
        res = so.optim.solve_log_barrier_qp(q_in, b_spd, tol=1e-11)
        assert res["converged"] is True
        assert res["status"] == "converged"
        assert res["max_kkt_error"] <= 1e-10
        assert np.max(np.abs(res["weights"] - w_ref)) <= 1e-10
        assert np.max(np.abs(res["y"] - y_ref)) / np.max(np.abs(y_ref)) <= 1e-10
        assert np.max(np.abs(res["contributions"] - b_bar)) <= 1e-10

    # High-correlation SPD (rho = 0.99, 0.999) and all-ones singular PSD (rho = 1.0)
    b4 = np.array([0.1, 0.25, 0.15, 0.5], dtype=np.float64)
    for rho in (0.99, 0.999, 1.0):
        q = np.full((4, 4), rho, dtype=np.float64)
        np.fill_diagonal(q, 1.0)
        res = so.optim.solve_log_barrier_qp(q, b4, tol=1e-11)
        assert res["converged"] is True
        assert res["max_kkt_error"] <= 1e-10
        assert np.max(np.abs(res["contributions"] - b4)) <= 1e-10
        if rho < 1.0:
            y_r, w_r, _ = ref_log_barrier_qp_scipy(q, b4)
            assert np.max(np.abs(res["weights"] - w_r)) <= 1e-10
            assert np.max(np.abs(res["y"] - y_r)) / np.max(np.abs(y_r)) <= 1e-10
        else:
            # Analytic exact solution for Q = 1 1^T: w* = b / sum(b), y* = b / sqrt(sum(b))
            np.testing.assert_allclose(res["weights"], b4, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(res["y"], b4 / np.sqrt(np.sum(b4)), rtol=1e-10, atol=1e-10)


def test_log_barrier_qp_extreme_dyadic_mpmath_and_invariances() -> None:
    # 1. Exact diagonal in 0 iterations
    d = np.array([2.0**-400, 1.0, 2.0**400], dtype=np.float64)
    b = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    res_diag = so.optim.solve_log_barrier_qp(np.diag(d), b)
    assert res_diag["converged"] is True
    assert res_diag["iterations"] == 0
    assert res_diag["used_ccd_fallback"] is False
    with mp.workdps(50):
        y_mp = [mp.sqrt(mp.mpf(float(bi)) / mp.mpf(float(di))) for bi, di in zip(b, d, strict=True)]
        s_mp = mp.fsum(y_mp)
        w_mp = [float(yi / s_mp) for yi in y_mp]
        for i in range(3):
            rel_y = abs(res_diag["y"][i] - float(y_mp[i])) / float(y_mp[i])
            assert rel_y <= 1e-15
            assert abs(res_diag["weights"][i] - w_mp[i]) <= 1e-15

    # 2. Mixed extreme conditioning Q = D C D with D = diag(2^-400, 1.0, 2^+400), rho = 0.8
    # Verify exact analytical mpmath solution (symmetric correlation C => y_hat = [u0, u1, u2] solved in mpmath)
    rho = 0.8
    c_mat = np.full((3, 3), rho, dtype=np.float64)
    np.fill_diagonal(c_mat, 1.0)
    d_scale = np.array([2.0**-400, 1.0, 2.0**400], dtype=np.float64)
    q_mix = (d_scale[:, None] * c_mat) * d_scale[None, :]
    b_mix = np.array([1.0, 2.0, 5.0], dtype=np.float64)
    res_mix = so.optim.solve_log_barrier_qp(q_mix, b_mix, tol=1e-11)
    assert res_mix["converged"] is True
    assert res_mix["max_kkt_error"] <= 1e-11
    np.testing.assert_allclose(res_mix["contributions"], b_mix / np.sum(b_mix), atol=1e-11)

    # Compare equilibrated y_hat = d_scale * y against SciPy on C_mat (exact algebra: D y solves C)
    y_c_ref, _, _ = ref_log_barrier_qp_scipy(c_mat, b_mix)
    with mp.workdps(50):
        for i in range(3):
            expected_yi = float(mp.mpf(float(y_c_ref[i])) / mp.mpf(float(d_scale[i])))
            rel_err = abs(res_mix["y"][i] - expected_yi) / expected_yi
            assert rel_err <= 1e-10, f"coord {i} extreme-scale rel_err={rel_err:.3e}"

    # 3. Homogeneous scaling invariance: (2^400, 2^-300) and (3.7, 0.19)
    base = so.optim.solve_log_barrier_qp(c_mat, b_mix, tol=1e-11)
    for alpha, beta in ((2.0**400, 2.0**-300), (3.7, 0.19)):
        res_s = so.optim.solve_log_barrier_qp(c_mat * alpha, b_mix * beta, tol=1e-11)
        assert res_s["converged"] is True
        np.testing.assert_allclose(res_s["weights"], base["weights"], atol=1e-11)
        ratio = np.sqrt(beta / alpha)
        np.testing.assert_allclose(res_s["y"], base["y"] * ratio, rtol=1e-10, atol=0.0)

    # 4. Coordinate permutation invariance
    perm = np.array([2, 0, 1])
    res_p = so.optim.solve_log_barrier_qp(c_mat[np.ix_(perm, perm)], b_mix[perm], tol=1e-11)
    np.testing.assert_allclose(res_p["y"], base["y"][perm], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_p["weights"], base["weights"][perm], atol=1e-12)
    np.testing.assert_allclose(res_p["contributions"], base["contributions"][perm], atol=1e-12)


def test_log_barrier_qp_ccd_cancellation_free_and_negative_traps() -> None:
    # Trap (a): singular PSD with positive null vector [[1, -1], [-1, 1]] MUST fail closed
    q_null = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp(q_null, [0.5, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp(q_null, [0.2, 0.8])

    # Trap (b): CCD-only mode with huge s_i / sqrt(q_ii * b_i) ~ 1e10
    q_ccd = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    b_ccd = np.array([1e-20, 1.0], dtype=np.float64)
    res_ccd = so.optim.solve_log_barrier_qp(
        q_ccd, b_ccd, tol=1e-11, max_newton_iter=0, max_ccd_iter=5000
    )
    assert res_ccd["converged"] is True
    assert res_ccd["used_ccd_fallback"] is True
    assert res_ccd["max_kkt_error"] <= 1e-11
    # Verify exact 50-digit mpmath root for 2x2 system: y1*(y1 + 0.5*y2) = 1e-20, y2*(0.5*y1 + y2) = 1
    with mp.workdps(50):
        # Solve directly via mpmath Newton on the exact 2x2 equations
        y1 = mp.mpf("2e-20")
        y2 = mp.mpf("1.0")
        b1, b2 = mp.mpf("1e-20"), mp.mpf("1.0")
        for _ in range(10):
            y1 = (2 * b1) / (mp.mpf("0.5") * y2 + mp.hypot(mp.mpf("0.5") * y2, 2 * mp.sqrt(b1)))
            y2 = (2 * b2) / (mp.mpf("0.5") * y1 + mp.hypot(mp.mpf("0.5") * y1, 2 * mp.sqrt(b2)))
        assert abs(res_ccd["y"][0] - float(y1)) / float(y1) <= 1e-11
        assert abs(res_ccd["y"][1] - float(y2)) / float(y2) <= 1e-11

    # Trap (c): asymmetric, non-positive diagonal, indefinite, non-positive b, NaN/Inf
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp([[1.0, 0.5], [0.0, 1.0]], [0.5, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp([[0.0, 0.0], [0.0, 1.0]], [0.5, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp([[1.0, 2.0], [2.0, 1.0]], [0.5, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp(np.eye(2), [0.0, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp(np.eye(2), [np.nan, 0.5])
    with pytest.raises(so.StatOxideError):
        so.optim.solve_log_barrier_qp([[1.0, np.inf], [np.inf, 1.0]], [0.5, 0.5])

    # S3 regression: 3x3 SPD off-diagonal sign cancellation converges cleanly in Newton
    q_cancel = np.array([[1.0, 0.6, -0.6], [0.6, 1.0, -0.5], [-0.6, -0.5, 1.0]], dtype=np.float64)
    res_cancel = so.optim.solve_log_barrier_qp(q_cancel, [1e-28, 1.0, 1.0 + 1e-8])
    assert res_cancel["converged"] is True
    assert res_cancel["used_ccd_fallback"] is False
    assert res_cancel["iterations"] <= 30
    assert res_cancel["max_kkt_error"] <= 1e-10

    # S4 regression: finite b = [1e308, 1e308] raises StatOxideError (NumericalInstability)
    with pytest.raises(so.StatOxideError, match="overflowed"):
        so.optim.solve_log_barrier_qp(np.eye(2), [1e308, 1e308])
