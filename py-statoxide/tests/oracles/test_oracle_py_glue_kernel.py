"""Independent external-ecosystem oracle tests for kernel `so-py` Tier-A parity bindings.

Covers all 28 tracked Python Tier-A gaps closed across the 4 kernel crates:
  - `statoxide.special` (`so-special`): `norm_pdf`, `student_t_cdf`, `ncf_sf`, `ncf_log_pdf`
  - `statoxide.linalg` (`so-linalg`): `equilibrated_cholesky_solve`, `equilibrated_lu_solve`,
    `gen_sym_eig`, `generalized_eigenvalues`, `real_eigenvalues`, `low_rank_plus_diag_matvec`,
    `low_rank_plus_diag_quad_form`, `banded_spd_trace_ainv_b`, `cholesky_with_jitter`,
    `factor_equilibrated_qr_mat`, `gram_xtx`, `gram_xtwx`, `solve_symmetric_toeplitz`,
    `symmetric_inverse_or_pinv`, `inv_sqrt_psd`, `nearest_psd`, `psd_pinv`, `sparse_csc_spmv`
  - `statoxide.optim` (`so-optim`): `project_box_simplex`, `solve_elastic_net_gram_cd`,
    `solve_elastic_net_gram_path`, `solve_non_negative_gram_ridge_active_set`
  - `statoxide.infer` (`so-infer`): `BootstrapJointEstimate` (+ `ResamplingPlan.ols_joint_xy`),
    `ess_basic_matrix`, `hac_mean_test`
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.optimize as sopt
import scipy.sparse as sp
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import ElasticNet, Ridge

import statoxide as so

pytestmark = pytest.mark.oracle


# ============================================================================
# 1. `statoxide.special` (4 symbols) vs `scipy.stats`
# ============================================================================


def test_special_norm_pdf_and_student_t_cdf_vs_scipy() -> None:
    """Verify `norm_pdf` and `student_t_cdf` across scalar, vector, broadcast, and tail regimes."""
    xs = np.array([-30.0, -10.0, -3.5, -1.0, -0.5, 0.0, 0.5, 1.0, 3.5, 10.0, 30.0])
    np.testing.assert_allclose(so.special.norm_pdf(xs), stats.norm.pdf(xs), rtol=1e-14, atol=1e-300)
    assert math.isclose(so.special.norm_pdf(1.5), float(stats.norm.pdf(1.5)), rel_tol=1e-14)
    assert math.isnan(so.special.norm_pdf(float("nan")))
    assert so.special.norm_pdf(40.0) == 0.0

    ts = np.array([-8.0, -2.5, -1.0, -0.1, 0.0, 0.1, 1.0, 2.5, 8.0])
    for df in (0.5, 1.0, 3.0, 10.0, 100.0, 1e6):
        got = so.special.student_t_cdf(ts, df)
        ref = stats.t.cdf(ts, df)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)
    dfs = np.array([1.0, 2.0, 5.0, 10.0, 30.0, 50.0, 100.0, 500.0, 1000.0])
    np.testing.assert_allclose(
        so.special.student_t_cdf(ts, dfs), stats.t.cdf(ts, dfs), rtol=1e-12, atol=1e-14
    )
    assert math.isclose(
        so.special.student_t_cdf(2.0, 5.0), float(stats.t.cdf(2.0, 5.0)), rel_tol=1e-13
    )
    assert math.isnan(so.special.student_t_cdf(1.0, -2.0))


def test_special_ncf_sf_and_ncf_log_pdf_vs_scipy() -> None:
    """Verify `ncf_sf` and `ncf_log_pdf` against `scipy.stats.ncf` (scalar & array broadcast)."""
    xs = np.array([0.2, 0.8, 1.5, 3.0, 6.0, 12.0])
    for df1, df2, nc in ((3.0, 10.0, 0.0), (4.0, 12.0, 2.5), (8.0, 25.0, 15.0)):
        got_sf = so.special.ncf_sf(xs, df1, df2, nc)
        # Note: scipy.stats.ncf.sf(..., nc=0.0) in SciPy 1.18 has an upstream bug returning sf - 1;
        # central F (nc == 0) matches scipy.stats.f.sf directly.
        ref_sf = stats.f.sf(xs, df1, df2) if nc == 0.0 else stats.ncf.sf(xs, df1, df2, nc)
        np.testing.assert_allclose(got_sf, ref_sf, rtol=1e-10, atol=1e-13)

        got_lp = so.special.ncf_log_pdf(xs, df1, df2, nc)
        ref_lp = stats.ncf.logpdf(xs, df1, df2, nc)
        np.testing.assert_allclose(got_lp, ref_lp, rtol=1e-10, atol=1e-12)

        # Partition of unity: cdf + sf == 1
        got_cdf = so.special.ncf_cdf(xs, df1, df2, nc)
        np.testing.assert_allclose(got_cdf + got_sf, 1.0, rtol=1e-13, atol=1e-13)

    assert math.isclose(
        so.special.ncf_sf(2.5, 5.0, 12.0, 3.0),
        float(stats.ncf.sf(2.5, 5.0, 12.0, 3.0)),
        rel_tol=1e-10,
    )
    assert math.isclose(
        so.special.ncf_log_pdf(2.5, 5.0, 12.0, 3.0),
        float(stats.ncf.logpdf(2.5, 5.0, 12.0, 3.0)),
        rel_tol=1e-10,
    )
    assert math.isnan(so.special.ncf_sf(1.0, -1.0, 5.0, 1.0))
    assert math.isnan(so.special.ncf_log_pdf(1.0, 2.0, 5.0, -1.0))


# ============================================================================
# 2. `statoxide.linalg` (18 symbols covering 17 tracked gaps) vs `scipy.linalg`
# ============================================================================


def test_linalg_equilibrated_cholesky_lu_and_qr_vs_scipy() -> None:
    """Verify `equilibrated_cholesky_solve`, `equilibrated_lu_solve`, `factor_equilibrated_qr_mat`."""
    rng = np.random.default_rng(202621)
    n = 6
    m = rng.normal(size=(n, n))
    a_spd = m.T @ m + 2.0 * np.eye(n)
    b1 = rng.normal(size=n)
    b2 = rng.normal(size=(n, 3))

    # RowMajor (C) and ColMajor (F) vs scipy.linalg.solve
    for mat_in in (np.ascontiguousarray(a_spd), np.asfortranarray(a_spd)):
        x1 = so.linalg.equilibrated_cholesky_solve(mat_in, b1)
        x2 = so.linalg.equilibrated_cholesky_solve(mat_in, b2)
        np.testing.assert_allclose(x1, sla.solve(a_spd, b1, assume_a="pos"), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(x2, sla.solve(a_spd, b2, assume_a="pos"), rtol=1e-12, atol=1e-12)

    # Extreme diagonal scale separation (2^-400 vs 2^400) where naive solve loses accuracy
    mixed = np.diag([2.0**-400, 2.0**400])
    rhs_mixed = np.array([2.0**-200, 2.0**200])
    sol_mixed = so.linalg.equilibrated_cholesky_solve(mixed, rhs_mixed)
    np.testing.assert_allclose(sol_mixed, np.array([2.0**200, 2.0**-200]), rtol=1e-14)

    # Adaptive jitter recovers singular PSD matrix; strict rejects it
    sing = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(so.StatOxideError):
        so.linalg.equilibrated_cholesky_solve(sing, np.array([2.0, 2.0]), adaptive_jitter=False)
    sol_jit = so.linalg.equilibrated_cholesky_solve(
        sing, np.array([2.0, 2.0]), adaptive_jitter=True
    )
    assert np.all(np.isfinite(sol_jit))

    # Equilibrated LU on non-symmetric and badly scaled square matrices (C & F order, 1D & 2D RHS)
    a_gen = rng.normal(size=(n, n)) + 3.0 * np.eye(n)
    for mat_in in (np.ascontiguousarray(a_gen), np.asfortranarray(a_gen)):
        lu1 = so.linalg.equilibrated_lu_solve(mat_in, b1)
        lu2 = so.linalg.equilibrated_lu_solve(mat_in, b2)
        np.testing.assert_allclose(lu1, sla.solve(a_gen, b1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lu2, sla.solve(a_gen, b2), rtol=1e-12, atol=1e-12)

    lu_mixed = so.linalg.equilibrated_lu_solve(mixed, np.ascontiguousarray(mixed))
    np.testing.assert_allclose(lu_mixed, np.eye(2), rtol=1e-14, atol=1e-14)

    # Column-equilibrated QR on extreme-scale + zero + collinear columns
    x_qr = np.column_stack(
        [
            np.array([1.0, 2.0, 3.0, 4.0]) * 1e100,
            np.zeros(4),
            np.array([1.0, -1.0, 2.0, -2.0]) * 1e-100,
            np.array([2.0, 4.0, 6.0, 8.0]) * 1e100,
        ]
    )
    for mat_in in (np.ascontiguousarray(x_qr), np.asfortranarray(x_qr)):
        res = so.linalg.factor_equilibrated_qr_mat(mat_in)
        assert res["rank"] == 2
        np.testing.assert_array_equal(res["is_zero"], np.array([False, True, False, False]))
        a_eq = res["a_equilibrated"]
        scales = res["scales"]
        np.testing.assert_allclose(a_eq * scales[None, :], x_qr, rtol=1e-15, atol=0.0)
        assert len(res["pivot_order"]) == 4

    x_nan = a_gen.copy()
    x_nan[0, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.linalg.equilibrated_lu_solve(x_nan, b1)


def test_linalg_eigen_solvers_vs_scipy() -> None:
    """Verify `gen_sym_eig`, `generalized_eigenvalues`, and `real_eigenvalues` vs `scipy.linalg`."""
    rng = np.random.default_rng(202622)
    n = 5
    u = rng.normal(size=(n, n))
    a = 0.5 * (u + u.T)
    v = rng.normal(size=(n, n))
    b = v.T @ v + 1.5 * np.eye(n)

    ref_vals, _ = sla.eigh(a, b)
    for a_in, b_in in (
        (np.ascontiguousarray(a), np.ascontiguousarray(b)),
        (np.asfortranarray(a), np.asfortranarray(b)),
    ):
        vals, vecs = so.linalg.gen_sym_eig(a_in, b_in)
        np.testing.assert_allclose(vals, ref_vals, rtol=1e-12, atol=1e-12)
        # B-orthonormality: V^T B V == I and residual A V == B V Lambda
        np.testing.assert_allclose(vecs.T @ b @ vecs, np.eye(n), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(a @ vecs, b @ vecs * vals[None, :], rtol=1e-12, atol=1e-12)

        vals_only = so.linalg.generalized_eigenvalues(a_in, b_in)
        np.testing.assert_allclose(vals_only, ref_vals, rtol=1e-12, atol=1e-12)

    # Real eigenvalues including complex conjugate pairs (rotation + general matrix)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    rot_eigs = so.linalg.real_eigenvalues(rot)
    assert np.iscomplexobj(rot_eigs)
    np.testing.assert_allclose(
        np.sort_complex(rot_eigs), np.sort_complex(sla.eigvals(rot)), rtol=1e-13, atol=1e-13
    )

    nonsym = rng.normal(size=(n, n))
    for mat_in in (np.ascontiguousarray(nonsym), np.asfortranarray(nonsym)):
        got_eigs = so.linalg.real_eigenvalues(mat_in)
        ref_eigs = sla.eigvals(nonsym)
        np.testing.assert_allclose(
            np.sort_complex(got_eigs), np.sort_complex(ref_eigs), rtol=1e-11, atol=1e-11
        )

    # Non-PD B must raise StatOxideError
    with pytest.raises(so.StatOxideError):
        so.linalg.generalized_eigenvalues(a, np.zeros((n, n)))


def test_linalg_psd_jitter_gram_low_rank_toeplitz_banded_and_sparse_vs_scipy() -> None:
    """Verify PSD helpers, jitter Cholesky, Gram, LowRankPlusDiag, Toeplitz, banded trace, spmv."""
    rng = np.random.default_rng(202623)

    # 1. cholesky_with_jitter: SPD exact + PSD stabilization
    m = rng.normal(size=(5, 5))
    a_spd = m.T @ m + np.eye(5)
    for mat_in in (np.ascontiguousarray(a_spd), np.asfortranarray(a_spd)):
        c_res = so.linalg.cholesky_with_jitter(mat_in)
        l_mat = c_res["lower"]
        np.testing.assert_allclose(l_mat @ l_mat.T, a_spd, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(l_mat, sla.cholesky(a_spd, lower=True), rtol=1e-12, atol=1e-12)
        _, ref_logdet = np.linalg.slogdet(a_spd)
        assert math.isclose(c_res["log_det"], float(ref_logdet), rel_tol=1e-12)

    a_psd = m[:, :3] @ m[:, :3].T  # rank 3
    c_psd = so.linalg.cholesky_with_jitter(a_psd, scale_floor=0.0)
    l_psd = c_psd["lower"]
    np.testing.assert_allclose(l_psd @ l_psd.T, a_psd, rtol=1e-10, atol=1e-10)

    # 2. symmetric_inverse_or_pinv: SPD, nonsingular indefinite, and singular PSD
    inv_spd = so.linalg.symmetric_inverse_or_pinv(a_spd)
    np.testing.assert_allclose(inv_spd, sla.inv(a_spd), rtol=1e-12, atol=1e-12)

    a_indef = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.5], [0.0, 0.5, -3.0]])
    inv_indef = so.linalg.symmetric_inverse_or_pinv(a_indef)
    np.testing.assert_allclose(inv_indef, sla.inv(a_indef), rtol=1e-12, atol=1e-12)

    pinv_sing = so.linalg.symmetric_inverse_or_pinv(a_psd)
    np.testing.assert_allclose(pinv_sing, sla.pinv(a_psd, rtol=1e-10), rtol=1e-10, atol=1e-10)

    # 3. inv_sqrt_psd, nearest_psd, psd_pinv
    inv_sqrt = so.linalg.inv_sqrt_psd(a_spd)
    np.testing.assert_allclose(inv_sqrt @ inv_sqrt, sla.inv(a_spd), rtol=1e-12, atol=1e-12)

    eigvals_i, eigvecs_i = sla.eigh(a_indef)
    ref_nearest = (eigvecs_i * np.maximum(eigvals_i, 0.1)[None, :]) @ eigvecs_i.T
    got_nearest = so.linalg.nearest_psd(a_indef, min_eig=0.1)
    np.testing.assert_allclose(got_nearest, ref_nearest, rtol=1e-12, atol=1e-12)

    got_pinv, got_rank = so.linalg.psd_pinv(a_psd, rel_tol=1e-12)
    assert got_rank == 3
    np.testing.assert_allclose(got_pinv, sla.pinv(a_psd, rtol=1e-12), rtol=1e-10, atol=1e-10)

    # 4. gram_xtx & gram_xtwx (C-order and F-order)
    x_des = rng.normal(size=(40, 7))
    w_signed = rng.normal(size=40)
    for x_in in (np.ascontiguousarray(x_des), np.asfortranarray(x_des)):
        np.testing.assert_allclose(
            so.linalg.gram_xtx(x_in), x_des.T @ x_des, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            so.linalg.gram_xtwx(x_in, w_signed),
            x_des.T @ (w_signed[:, None] * x_des),
            rtol=1e-12,
            atol=1e-12,
        )

    # 5. LowRankPlusDiag matvec & quad_form (C-order and F-order)
    b_fac = rng.normal(size=(4, 9))
    v_vec = rng.normal(size=9)
    alpha, diag_val = 0.75, 2.5
    h_dense = alpha * (b_fac.T @ b_fac) + diag_val * np.eye(9)
    for b_in in (np.ascontiguousarray(b_fac), np.asfortranarray(b_fac)):
        np.testing.assert_allclose(
            so.linalg.low_rank_plus_diag_matvec(alpha, b_in, diag_val, v_vec),
            h_dense @ v_vec,
            rtol=1e-13,
            atol=1e-13,
        )
        qf = so.linalg.low_rank_plus_diag_quad_form(alpha, b_in, diag_val, v_vec)
        assert math.isclose(qf, float(v_vec @ h_dense @ v_vec), rel_tol=1e-13)

    # 6. solve_symmetric_toeplitz vs scipy.linalg.solve_toeplitz
    first_col = np.array([5.0, 1.2, -0.4, 0.2, 0.05, -0.02])
    rhs_t = rng.normal(size=6)
    got_toep = so.linalg.solve_symmetric_toeplitz(first_col, rhs_t)
    ref_toep = sla.solve_toeplitz(first_col, rhs_t)
    np.testing.assert_allclose(got_toep, ref_toep, rtol=1e-12, atol=1e-12)
    with pytest.raises(so.StatOxideError):
        so.linalg.solve_symmetric_toeplitz(np.array([1.0, 2.0]), np.array([1.0, 1.0]))

    # 7. banded_spd_trace_ainv_b vs dense np.trace(inv(A) @ B)
    n_b = 12
    a_d0 = np.full(n_b, 4.0)
    a_d1 = np.full(n_b - 1, -1.0)
    b_d0 = np.linspace(1.0, 3.0, n_b)
    b_d1 = np.full(n_b - 1, 0.4)
    a_dense = np.diag(a_d0) + np.diag(a_d1, -1) + np.diag(a_d1, 1)
    b_dense = np.diag(b_d0) + np.diag(b_d1, -1) + np.diag(b_d1, 1)
    got_tr = so.linalg.banded_spd_trace_ainv_b([a_d0, a_d1], [b_d0, b_d1])
    ref_tr = float(np.trace(sla.inv(a_dense) @ b_dense))
    assert math.isclose(got_tr, ref_tr, rel_tol=1e-12)

    # 8. sparse_csc_spmv vs scipy.sparse.csc_matrix @ x
    dense_sp = np.array(
        [
            [3.0, 0.0, -1.5, 0.0],
            [0.0, 2.0, 0.0, 4.0],
            [0.5, 0.0, 1.0, -2.0],
        ]
    )
    csc = sp.csc_matrix(dense_sp)
    x_sp = np.array([1.5, -2.0, 0.25, 3.0])
    got_spmv = so.linalg.sparse_csc_spmv(
        csc.shape[0], csc.shape[1], csc.indptr, csc.indices, csc.data, x_sp
    )
    np.testing.assert_allclose(got_spmv, csc @ x_sp, rtol=1e-14, atol=1e-14)
    with pytest.raises(so.StatOxideError):
        so.linalg.sparse_csc_spmv(
            csc.shape[0], csc.shape[1], csc.indptr, csc.indices, csc.data, np.array([1.0])
        )


# ============================================================================
# 3. `statoxide.optim` (4 symbols) vs `scipy.optimize` & `scikit-learn`
# ============================================================================


def test_optim_project_box_simplex_vs_scipy_slsqp_and_kkt() -> None:
    """Verify `project_box_simplex` against `scipy.optimize.minimize` (SLSQP) and exact KKT."""
    v = np.array([0.8, -0.3, 1.4, 0.2, 0.9])
    lb = np.array([0.0, -0.5, 0.1, 0.0, 0.05])
    ub = np.array([0.5, 0.4, 0.8, 0.6, 0.5])
    target = 1.2

    got = so.optim.project_box_simplex(v, lb, ub, target_sum=target)
    res = sopt.minimize(
        lambda x: 0.5 * float(np.sum((x - v) ** 2)),
        np.full_like(v, target / len(v)),
        jac=lambda x: x - v,
        bounds=list(zip(lb, ub, strict=True)),
        constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - target), "jac": np.ones_like},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert res.success
    np.testing.assert_allclose(got, res.x, rtol=1e-8, atol=1e-8)
    assert math.isclose(float(np.sum(got)), target, rel_tol=1e-13, abs_tol=1e-13)
    assert np.all(got >= lb - 1e-14) and np.all(got <= ub + 1e-14)

    # Scalar infinite upper bound matches project_simplex
    got_unbounded_hi = so.optim.project_box_simplex(v, 0.0, float("inf"), target_sum=1.5)
    np.testing.assert_allclose(got_unbounded_hi, so.optim.project_simplex(v, 1.5), rtol=1e-13)

    # Two-sided infinite bounds match affine hyperplane projection v + ((s - sum(v)) / p)
    got_plane = so.optim.project_box_simplex(v, float("-inf"), float("inf"), target_sum=2.0)
    np.testing.assert_allclose(got_plane, v + (2.0 - np.sum(v)) / len(v), rtol=1e-13)

    # Infeasible bounds & NaN must raise StatOxideError
    with pytest.raises(so.StatOxideError):
        so.optim.project_box_simplex(np.array([1.0, 2.0]), 0.0, 0.4, target_sum=1.0)
    with pytest.raises(so.StatOxideError):
        so.optim.project_box_simplex(np.array([1.0, np.nan]), 0.0, 1.0, target_sum=1.0)


def test_optim_gram_elastic_net_and_non_negative_ridge_vs_sklearn_and_nnls() -> None:
    """Verify `solve_elastic_net_gram_cd`, `solve_elastic_net_gram_path`, and NN Gram Ridge."""
    rng = np.random.default_rng(202631)
    n, p = 120, 8
    x = rng.normal(size=(n, p))
    beta_true = np.array([1.8, -1.2, 0.9, 0.0, 0.6, -0.5, 0.0, 0.4])
    y = 1.25 + x @ beta_true + rng.normal(scale=0.4, size=n)

    x_mean = x.mean(axis=0)
    y_mean = float(y.mean())
    x_c = x - x_mean
    y_c = y - y_mean
    g_c = x_c.T @ x_c
    c_c = x_c.T @ y_c

    lam, alpha = 0.12, 0.6
    sk_en = ElasticNet(
        alpha=lam, l1_ratio=alpha, fit_intercept=True, tol=1e-13, max_iter=30000
    ).fit(x, y)

    for g_in in (np.ascontiguousarray(g_c), np.asfortranarray(g_c)):
        res_cd = so.optim.solve_elastic_net_gram_cd(
            g_in, c_c, n, lam, alpha=alpha, x_mean=x_mean, y_mean=y_mean, tol=1e-12
        )
        assert res_cd["converged"] is True
        np.testing.assert_allclose(res_cd["coef"], sk_en.coef_, rtol=1e-8, atol=1e-8)
        assert math.isclose(res_cd["intercept"], float(sk_en.intercept_), rel_tol=1e-8)

    # Regularization path vs sklearn ElasticNet at each lambda
    lambdas = np.array([1.2, 0.5, 0.2, 0.08, 0.02])
    path = so.optim.solve_elastic_net_gram_path(
        g_c, c_c, n, lambdas, alpha=alpha, x_mean=x_mean, y_mean=y_mean, tol=1e-12
    )
    assert path["coefs"].shape == (len(lambdas), p)
    assert np.all(path["converged"])
    for idx, lv in enumerate(lambdas):
        sk_k = ElasticNet(alpha=float(lv), l1_ratio=alpha, fit_intercept=True, tol=1e-13).fit(x, y)
        np.testing.assert_allclose(path["coefs"][idx], sk_k.coef_, rtol=1e-7, atol=1e-7)
        assert math.isclose(float(path["intercepts"][idx]), float(sk_k.intercept_), rel_tol=1e-7)

    # Non-negative Gram Ridge active-set vs sklearn Ridge(positive=True) & scipy.optimize.nnls
    g_raw = x.T @ x
    c_raw = x.T @ y
    lam_ridge = 3.5
    sk_nn = Ridge(alpha=lam_ridge, fit_intercept=False, positive=True, tol=1e-12).fit(x, y)
    x_aug = np.vstack([x, math.sqrt(lam_ridge) * np.eye(p)])
    y_aug = np.concatenate([y, np.zeros(p)])
    nnls_ref, _ = sopt.nnls(x_aug, y_aug)

    for g_in in (np.ascontiguousarray(g_raw), np.asfortranarray(g_raw)):
        coef_nn = so.optim.solve_non_negative_gram_ridge_active_set(
            g_in, c_raw, n, lam_ridge, tol=1e-12
        )
        assert np.all(coef_nn >= -1e-15)
        np.testing.assert_allclose(coef_nn, nnls_ref, rtol=1e-12, atol=1e-12)
        # sklearn Ridge(positive=True) solves via L-BFGS-B (~1e-7 accuracy vs exact active-set NNLS).
        np.testing.assert_allclose(coef_nn, sk_nn.coef_, rtol=1e-6, atol=1e-6)

    # Error guard: x_mean provided with fit_intercept=False must fail cleanly
    with pytest.raises(so.StatOxideError):
        so.optim.solve_elastic_net_gram_cd(
            g_c, c_c, n, lam, fit_intercept=False, x_mean=x_mean, y_mean=y_mean
        )


# ============================================================================
# 4. `statoxide.infer` (3 symbols) vs `statsmodels` & Textbook Oracles
# ============================================================================


def _reference_split_ess_basic(draws: np.ndarray) -> float:
    """Independent time-domain Vehtari et al. (2021) Eqs. 10-11 basic split-chain ESS reference."""
    arr = np.atleast_2d(np.asarray(draws, dtype=np.float64))
    n_chains, n_draws = arr.shape
    half = n_draws // 2
    split = np.empty((2 * n_chains, half), dtype=np.float64)
    for c in range(n_chains):
        split[2 * c] = arr[c, :half]
        split[2 * c + 1] = arr[c, n_draws - half :]
    m, n = split.shape
    total = float(m * n)
    means = split.mean(axis=1)
    centered = split - means[:, None]
    w = float(np.mean(np.sum(centered**2, axis=1) / (n - 1)))
    b = float(n * np.var(means, ddof=1))
    var_plus = ((n - 1.0) / n) * w + (1.0 / n) * b
    if var_plus <= 0.0:
        return total

    # Direct O(m * n^2) time-domain autocovariance (independent of FFT implementation)
    ac = np.empty(n, dtype=np.float64)
    for lag in range(n):
        ac[lag] = float(np.sum(centered[:, : n - lag] * centered[:, lag:])) / (m * (n - 1))
    rho = 1.0 - (w - ac) / var_plus

    sum_p = 0.0
    min_p = float("inf")
    has_pair = False
    for k in range(n // 2):
        pk = float(rho[2 * k] + rho[2 * k + 1])
        if pk <= 0.0:
            break
        min_p = min(min_p, pk)
        sum_p += min_p
        has_pair = True
    if not has_pair:
        return total
    tau = max(-1.0 + 2.0 * sum_p, 1.0 / max(math.log10(total), 1.0))
    return float(np.clip(total / tau, 1.0, total * max(math.log10(total), 1.0)))


def test_infer_bootstrap_joint_estimate_vs_numpy_and_paired_algebra() -> None:
    """Verify `BootstrapJointEstimate` construction, `vcov`, `std_errors`, `component`, `contrast`."""
    rng = np.random.default_rng(202641)
    n, p, b_reps = 50, 3, 200
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    y = 1.0 + 2.0 * x[:, 1] - 1.5 * x[:, 2] + rng.normal(scale=0.5, size=n)

    samp = so.infer.sample_from_ids(np.arange(n, dtype=np.int64))
    plan = samp.resampling_plan("iid", n_replicates=b_reps, seed=77)

    # End-to-end producer via ResamplingPlan.ols_joint_xy
    joint_ols = plan.ols_joint_xy(x, y)
    assert isinstance(joint_ols, so.infer.BootstrapJointEstimate)
    assert joint_ols.n_params == p
    assert joint_ols.n_replicates == b_reps

    reps = joint_ols.replicates
    assert reps.shape == (b_reps, p)
    np.testing.assert_allclose(joint_ols.vcov(), np.cov(reps, rowvar=False, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(joint_ols.std_errors(), np.std(reps, axis=0, ddof=1), rtol=1e-12)

    # Component & linear contrast must preserve exact paired plan identity & algebra
    c0 = joint_ols.component(0)
    c1 = joint_ols.component(1)
    w_con = np.array([1.0, -2.0, 0.5])
    con = joint_ols.contrast(w_con, label="linear_combo")
    manual_con = c0 - 2.0 * c1 + 0.5 * joint_ols.component(2)
    assert con.same_plan(manual_con)
    assert math.isclose(con.estimate, manual_con.estimate, rel_tol=1e-12)
    np.testing.assert_allclose(con.replicates, manual_con.replicates, rtol=1e-12, atol=1e-12)
    ci_bca = con.ci(method="bca", conf_level=0.95)
    assert ci_bca is not None and ci_bca.lower < con.estimate < ci_bca.upper

    # Direct static constructor BootstrapJointEstimate.from_replicates (C-order & F-order)
    est_hat = np.array([1.2, -0.4, 2.5])
    rep_mat = est_hat[None, :] + rng.normal(scale=0.2, size=(b_reps, p))
    loo_mat = est_hat[None, :] + rng.normal(scale=0.05, size=(n, p))
    names = ["alpha", "beta", "gamma"]
    j_c = so.infer.BootstrapJointEstimate.from_replicates(
        plan, est_hat, np.ascontiguousarray(rep_mat), jackknife_loo=loo_mat, col_names=names
    )
    j_f = so.infer.BootstrapJointEstimate.from_replicates(
        plan, est_hat, np.asfortranarray(rep_mat), jackknife_loo=np.asfortranarray(loo_mat)
    )
    assert j_c.same_plan(j_f)
    assert j_c.col_names == names
    np.testing.assert_allclose(j_c.vcov(), np.cov(rep_mat, rowvar=False, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(j_c.vcov(), j_f.vcov(), rtol=1e-13)
    assert j_c.component(1).label == "beta"
    assert j_c.jackknife_loo is not None and j_c.jackknife_loo.shape == (n, p)

    # Shape mismatch must raise StatOxideError
    with pytest.raises(so.StatOxideError):
        so.infer.BootstrapJointEstimate.from_replicates(plan, est_hat, rep_mat[:-1])


def test_infer_ess_basic_matrix_vs_textbook_geyer() -> None:
    """Verify `ess_basic_matrix` against independent time-domain Vehtari (2021) Geyer ESS."""
    rng = np.random.default_rng(202642)
    n_chains, n_draws = 4, 240
    chains = np.zeros((n_chains, n_draws))
    for c in range(n_chains):
        val = float(rng.normal())
        for t in range(n_draws):
            val = 0.6 * val + math.sqrt(1.0 - 0.36) * float(rng.normal())
            chains[c, t] = val

    ref_ess = _reference_split_ess_basic(chains)
    got_c = so.infer.ess_basic_matrix(np.ascontiguousarray(chains))
    got_f = so.infer.ess_basic_matrix(np.asfortranarray(chains))
    assert math.isclose(got_c, ref_ess, rel_tol=1e-10)
    assert math.isclose(got_f, ref_ess, rel_tol=1e-10)

    # Single-chain 1D input and odd-length chain check
    ref_1d = _reference_split_ess_basic(chains[0, :-1])
    got_1d = so.infer.ess_basic_matrix(chains[0, :-1])
    assert math.isclose(got_1d, ref_1d, rel_tol=1e-10)

    # NaN and too-short chain errors
    bad = chains.copy()
    bad[1, 5] = np.nan
    with pytest.raises(so.StatOxideError):
        so.infer.ess_basic_matrix(bad)
    with pytest.raises(so.StatOxideError):
        so.infer.ess_basic_matrix(np.array([[1.0, 2.0, 3.0]]))


def test_infer_hac_mean_test_vs_statsmodels_and_direct_kernels() -> None:
    """Verify `hac_mean_test` against `statsmodels` Newey-West HAC and direct kernel formulas."""
    rng = np.random.default_rng(202643)
    n = 120
    x = np.empty(n, dtype=np.float64)
    val = 0.0
    for t in range(n):
        val = 0.5 * val + float(rng.normal())
        x[t] = 0.35 + val

    # 1. Fixed lags Bartlett vs statsmodels OLS(x ~ 1) HAC (adjust=False and adjust=True)
    for lags in (0, 2, 5):
        for adj in (False, True):
            got = so.infer.hac_mean_test(x, kernel="bartlett", lags=lags, small_sample_adjust=adj)
            sm_res = sm.OLS(x, np.ones((n, 1))).fit(
                cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": adj}
            )
            assert math.isclose(got["mean"], float(np.mean(x)), rel_tol=1e-13)
            assert math.isclose(got["se"], float(sm_res.bse[0]), rel_tol=1e-12)
            assert math.isclose(got["t_stat"], float(sm_res.tvalues[0]), rel_tol=1e-12)
            assert math.isclose(got["p_value"], float(sm_res.pvalues[0]), rel_tol=1e-12)
            assert math.isclose(got["long_run_variance"], n * (got["se"] ** 2), rel_tol=1e-13)
            assert got["n"] == n

    # 2. Automatic NW94 and Andrews(1991) parity against composable Estimate.infer(vcov="hac")
    samp = so.infer.sample_from_ids(
        np.arange(n, dtype=np.int64), time_ids=np.arange(n, dtype=np.int64)
    )
    est_mean = samp.mean_values(x)
    for kern, auto_rule in (
        ("bartlett", "nw94"),
        ("parzen", "andrews"),
        ("quadratic_spectral", "andrews"),
    ):
        fast = so.infer.hac_mean_test(x, kernel=kern, auto=auto_rule, small_sample_adjust=False)
        comp = est_mean.infer("hac", kernel=kern, auto=auto_rule)
        assert (
            comp.std_error is not None and comp.statistic is not None and comp.p_value is not None
        )
        assert math.isclose(fast["mean"], comp.estimate, rel_tol=1e-13)
        assert math.isclose(fast["se"], comp.std_error, rel_tol=1e-12)
        assert math.isclose(fast["t_stat"], comp.statistic, rel_tol=1e-12)
        assert math.isclose(fast["p_value"], comp.p_value, rel_tol=1e-12)

    # 3. Fixed continuous bandwidth and adversarial huge shift (+1e8)
    bw_res = so.infer.hac_mean_test(x, kernel="parzen", bandwidth=4.5, small_sample_adjust=False)
    bw_comp = est_mean.infer("hac", kernel="parzen", bandwidth=4.5)
    assert bw_comp.std_error is not None
    assert math.isclose(bw_res["se"], bw_comp.std_error, rel_tol=1e-12)

    x_shifted = x + 1e8
    shifted = so.infer.hac_mean_test(
        x_shifted, kernel="bartlett", lags=3, small_sample_adjust=False
    )
    unshifted_q = so.infer.hac_mean_test(
        x_shifted - 1e8, kernel="bartlett", lags=3, small_sample_adjust=False
    )
    base = so.infer.hac_mean_test(x, kernel="bartlett", lags=3, small_sample_adjust=False)
    assert math.isclose(shifted["se"], unshifted_q["se"], rel_tol=1e-14)
    assert math.isclose(shifted["se"], base["se"], rel_tol=1e-9)

    # 4. Constant series, mutually exclusive bandwidth args, and NaN must fail cleanly
    with pytest.raises(so.StatOxideError):
        so.infer.hac_mean_test(np.ones(10), lags=1)
    with pytest.raises(so.StatOxideError):
        so.infer.hac_mean_test(x, lags=2, auto="nw94")
    x_nan = x.copy()
    x_nan[4] = np.nan
    with pytest.raises(so.StatOxideError):
        so.infer.hac_mean_test(x_nan, lags=2)
