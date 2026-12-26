"""Live external oracle tests for GH #17 & #18 core primitives across
`statoxide.linalg`, `statoxide.stats`, and `statoxide.multivar`.

Validates independent NumPy/SciPy/scikit-learn parity (<= 1e-12) together with
layout (`RowMajor` == `ColMajor`), scale/shift invariance, and strict adversarial
boundary/error contracts (pure-finite NaN/Inf rejection, constant columns,
rank-deficient zero-padding, degenerate benchmarks, out-of-range shrinkage).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score

import statoxide as so

pytestmark = pytest.mark.oracle

# ============================================================================
# 1. GH #17e: LowRankPlusDiag::with_diag (vector diagonal)
# ============================================================================


def test_low_rank_plus_diag_vector_diag_vs_numpy_both_layouts() -> None:
    rng = np.random.default_rng(20260417)
    b_c = np.ascontiguousarray(rng.standard_normal((5, 9)), dtype=np.float64)
    b_f = np.asfortranarray(b_c)
    diag = np.array([0.5, 1.25, 3.0, 0.1, 4.5, 2.0, 0.75, 6.0, 1.5], dtype=np.float64)
    v = rng.standard_normal(9)
    alpha = 1.75

    h_dense = alpha * (b_c.T @ b_c) + np.diag(diag)
    ref_mv = h_dense @ v
    ref_qf = float(v @ ref_mv)

    for b in (b_c, b_f):
        mv = so.linalg.low_rank_plus_diag_matvec(alpha, b, diag, v)
        qf = so.linalg.low_rank_plus_diag_quad_form(alpha, b, diag, v)
        np.testing.assert_allclose(mv, ref_mv, rtol=1e-12, atol=1e-12)
        assert abs(qf - ref_qf) <= 1e-12 * max(1.0, abs(ref_qf))

    # Scalar diag backward compatibility still matches dense expansion.
    h_scalar = alpha * (b_c.T @ b_c) + 2.5 * np.eye(9)
    np.testing.assert_allclose(
        so.linalg.low_rank_plus_diag_matvec(alpha, b_c, 2.5, v),
        h_scalar @ v,
        rtol=1e-12,
        atol=1e-12,
    )
    assert abs(so.linalg.low_rank_plus_diag_quad_form(alpha, b_c, 2.5, v) - float(v @ h_scalar @ v)) <= 1e-12

    # Error guards: mismatched diag length and non-finite inputs.
    with pytest.raises(so.StatOxideError):
        so.linalg.low_rank_plus_diag_matvec(alpha, b_c, diag[:-1], v)
    bad_diag = diag.copy()
    bad_diag[3] = np.nan
    with pytest.raises(so.StatOxideError):
        so.linalg.low_rank_plus_diag_matvec(alpha, b_c, bad_diag, v)
    bad_diag[3] = np.inf
    with pytest.raises(so.StatOxideError):
        so.linalg.low_rank_plus_diag_quad_form(alpha, b_c, bad_diag, v)


# ============================================================================
# 2. GH #18c: SymEigSolver participation_ratio, nearest_psd(rel_floor), shrink_off_diagonal
# ============================================================================


def test_sym_eig_participation_ratio_vs_scipy_and_dyadic_scales() -> None:
    rng = np.random.default_rng(20260418)
    q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    eigs_true = np.array([-2.5, 0.0, 0.5, 1.5, 3.0, 5.0], dtype=np.float64)
    a_c = np.ascontiguousarray(q @ np.diag(eigs_true) @ q.T, dtype=np.float64)
    a_c = 0.5 * (a_c + a_c.T)
    a_f = np.asfortranarray(a_c)

    ref_eigs = sla.eigh(a_c, eigvals_only=True)
    pos = ref_eigs[ref_eigs > 0.0]
    ref_pr = float((np.sum(pos) ** 2) / np.sum(pos**2))

    pr_c = so.linalg.sym_eig_participation_ratio(a_c)
    pr_f = so.linalg.sym_eig_participation_ratio(a_f)
    assert abs(pr_c - ref_pr) <= 1e-12
    assert abs(pr_f - ref_pr) <= 1e-12

    # Exact dyadic scale invariance across extreme exponents.
    for scale in (2.0**-400, 2.0**400):
        pr_s = so.linalg.sym_eig_participation_ratio(a_c * scale)
        assert abs(pr_s - ref_pr) <= 1e-12

    # All non-positive eigenvalues -> 0.0; identity -> n.
    assert so.linalg.sym_eig_participation_ratio(-np.eye(4)) == 0.0
    assert abs(so.linalg.sym_eig_participation_ratio(np.eye(5)) - 5.0) <= 1e-13

    bad = a_c.copy()
    bad[0, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.linalg.sym_eig_participation_ratio(bad)


def test_nearest_psd_rel_floor_vs_scipy_both_layouts() -> None:
    rng = np.random.default_rng(18003)
    q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    lam = np.array([-1.5, -0.2, 0.01, 2.0, 10.0], dtype=np.float64)
    a_c = np.ascontiguousarray(q @ np.diag(lam) @ q.T, dtype=np.float64)
    a_c = 0.5 * (a_c + a_c.T)
    a_f = np.asfortranarray(a_c)

    abs_floor = 1e-4
    rel_floor = 0.1
    vals, vecs = sla.eigh(a_c)
    tau = max(abs_floor, rel_floor * max(float(np.max(vals)), 0.0))
    ref = vecs @ np.diag(np.maximum(vals, tau)) @ vecs.T
    ref = 0.5 * (ref + ref.T)

    for a in (a_c, a_f):
        out = so.linalg.nearest_psd(a, min_eig=abs_floor, rel_floor=rel_floor)
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(out, out.T)

    with pytest.raises(so.StatOxideError):
        so.linalg.nearest_psd(a_c, min_eig=0.0, rel_floor=-0.05)
    with pytest.raises(so.StatOxideError):
        so.linalg.nearest_psd(a_c, min_eig=0.0, rel_floor=np.nan)


def test_shrink_off_diagonal_vs_numpy_and_boundaries() -> None:
    rng = np.random.default_rng(18004)
    a_c = np.ascontiguousarray(rng.standard_normal((5, 5)), dtype=np.float64)
    a_f = np.asfortranarray(a_c)

    for shrinkage in (0.0, 0.35, 1.0):
        ref = a_c * (1.0 - shrinkage)
        np.fill_diagonal(ref, np.diag(a_c))
        if shrinkage == 1.0:
            ref = np.diag(np.diag(a_c))
        for a in (a_c, a_f):
            out = so.linalg.shrink_off_diagonal(a, shrinkage)
            np.testing.assert_allclose(out, ref, rtol=1e-14, atol=1e-14)
            np.testing.assert_array_equal(np.diag(out), np.diag(a_c))

    # Reject non-square, out-of-range shrinkage, and non-finite inputs.
    with pytest.raises(so.StatOxideError):
        so.linalg.shrink_off_diagonal(np.ones((3, 4)), 0.5)
    for bad_s in (-0.1, 1.1, np.nan, np.inf, -np.inf):
        with pytest.raises(so.StatOxideError):
            so.linalg.shrink_off_diagonal(a_c, bad_s)
    bad_a = a_c.copy()
    bad_a[2, 3] = np.nan
    with pytest.raises(so.StatOxideError):
        so.linalg.shrink_off_diagonal(bad_a, 0.5)


# ============================================================================
# 3. GH #17a: r2_oos (pure-finite, mean & zero benchmarks)
# ============================================================================


def test_r2_oos_vs_sklearn_and_numpy_with_strict_finite_guards() -> None:
    rng = np.random.default_rng(17001)
    y_true = rng.standard_normal(50) * 3.0 + 1.5
    y_pred = y_true + rng.standard_normal(50) * 0.7

    # Mean benchmark matches sklearn.metrics.r2_score.
    r2_mean = so.stats.r2_oos(y_true, y_pred, zero_benchmark=False)
    ref_mean = float(r2_score(y_true, y_pred))
    assert abs(r2_mean - ref_mean) <= 1e-13

    # Default argument uses mean benchmark.
    assert so.stats.r2_oos(y_true, y_pred) == r2_mean

    # Zero benchmark (Campbell-Thompson) matches 1 - sum((y - p)^2) / sum(y^2).
    r2_zero = so.stats.r2_oos(y_true, y_pred, zero_benchmark=True)
    ref_zero = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum(y_true**2))
    assert abs(r2_zero - ref_zero) <= 1e-13

    # Exact shift invariance (+1e12 on dyadic inputs) and shifted parity (+1e7) + extreme scale invariance.
    y_dy = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    p_dy = np.array([1.25, 1.75, 3.25, 3.75, 5.25], dtype=np.float64)
    r2_dy = so.stats.r2_oos(y_dy, p_dy, zero_benchmark=False)
    assert abs(so.stats.r2_oos(y_dy + 1e12, p_dy + 1e12, zero_benchmark=False) - r2_dy) <= 1e-13
    assert abs(
        so.stats.r2_oos(y_true + 1e7, y_pred + 1e7, zero_benchmark=False)
        - float(r2_score(y_true + 1e7, y_pred + 1e7))
    ) <= 1e-11
    for scale in (1e-140, 1e140):
        assert abs(so.stats.r2_oos(y_true * scale, y_pred * scale, zero_benchmark=False) - ref_mean) <= 1e-12
        assert abs(so.stats.r2_oos(y_true * scale, y_pred * scale, zero_benchmark=True) - ref_zero) <= 1e-12

    # Strict pure-finite rejection (NEVER silently drop NaN/Inf).
    for bad in (np.nan, np.inf, -np.inf):
        yt_bad = y_true.copy()
        yt_bad[4] = bad
        with pytest.raises(so.StatOxideError):
            so.stats.r2_oos(yt_bad, y_pred, zero_benchmark=False)
        yp_bad = y_pred.copy()
        yp_bad[7] = bad
        with pytest.raises(so.StatOxideError):
            so.stats.r2_oos(y_true, yp_bad, zero_benchmark=True)

    # Degenerate zero denominators & length mismatches.
    with pytest.raises(so.StatOxideError):
        so.stats.r2_oos(np.full(5, 3.0), np.linspace(1.0, 5.0, 5), zero_benchmark=False)
    with pytest.raises(so.StatOxideError):
        so.stats.r2_oos(np.zeros(5), np.linspace(1.0, 5.0, 5), zero_benchmark=True)
    with pytest.raises(so.StatOxideError):
        so.stats.r2_oos(y_true[:4], y_pred[:5], zero_benchmark=False)
    with pytest.raises(so.StatOxideError):
        so.stats.r2_oos(np.array([1.0]), np.array([1.0]), zero_benchmark=True)


# ============================================================================
# 4. GH #17c: PcaConfig / fit_pca (center, scale, constant col, zero_pad_rank_deficient)
# ============================================================================


def test_fit_pca_uncentered_constant_col_and_zero_pad_vs_numpy_sklearn() -> None:
    rng = np.random.default_rng(17003)
    x_c = np.ascontiguousarray(rng.standard_normal((20, 4)) + np.array([5.0, -3.0, 2.0, 1.0]), dtype=np.float64)
    x_f = np.asfortranarray(x_c)

    # 1. Centered PCA matches sklearn across RowMajor & ColMajor.
    sk = PCA(n_components=3, svd_solver="full").fit(x_c)
    for x in (x_c, x_f):
        res = so.multivar.fit_pca(x, n_components=3, center=True, scale=False)
        assert res["center"] is True
        np.testing.assert_allclose(res["singular_values"], sk.singular_values_, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res["explained_variance"], sk.explained_variance_, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res["explained_variance_ratio"], sk.explained_variance_ratio_, rtol=1e-12, atol=1e-12)
        # Orthonormal principal axes V^T V = I.
        np.testing.assert_allclose(res["components"].T @ res["components"], np.eye(3), atol=1e-12)

    # 2. Uncentered PCA (center=False, scale=False & scale=True) matches direct SVD.
    _, s_ref, vt_ref = np.linalg.svd(x_c, full_matrices=False)
    res_uc = so.multivar.fit_pca(x_c, center=False, scale=False, x_new=x_c)
    assert res_uc["center"] is False
    np.testing.assert_array_equal(res_uc["mean"], np.zeros(4))
    np.testing.assert_allclose(res_uc["singular_values"], s_ref, rtol=1e-12, atol=1e-12)
    # Principal axes match right singular vectors up to column sign.
    for j in range(4):
        assert abs(abs(float(res_uc["components"][:, j] @ vt_ref[j])) - 1.0) <= 1e-12
    np.testing.assert_allclose(res_uc["reconstructed"], x_c, rtol=1e-11, atol=1e-11)

    rms = np.sqrt(np.sum(x_c**2, axis=0) / (x_c.shape[0] - 1))
    s_uc_sc = np.linalg.svd(x_c / rms, full_matrices=False, compute_uv=False)
    res_uc_sc = so.multivar.fit_pca(x_c, center=False, scale=True, x_new=x_c)
    np.testing.assert_allclose(res_uc_sc["singular_values"], s_uc_sc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_uc_sc["reconstructed"], x_c, rtol=1e-11, atol=1e-11)

    # 3. Exact constant column (0.3 repeated) yields exact 0.0 trailing singular value and zero axis.
    x_const = np.column_stack([x_c[:, 0], np.full(20, 0.3), x_c[:, 2]])
    res_const = so.multivar.fit_pca(x_const, n_components=3, center=True, scale=False, zero_pad_rank_deficient=True)
    assert res_const["mean"][1] == 0.3
    assert res_const["singular_values"][2] == 0.0
    assert res_const["explained_variance_ratio"][2] == 0.0
    np.testing.assert_array_equal(res_const["components"][:, 2], np.zeros(3))

    # 4. Wide rank-deficient matrix (n = 4 < p = 6): strict rejects k=6, zero_pad_rank_deficient=True pads zeros.
    x_wide = np.ascontiguousarray(rng.standard_normal((4, 6)), dtype=np.float64)
    with pytest.raises(so.StatOxideError):
        so.multivar.fit_pca(x_wide, n_components=6, zero_pad_rank_deficient=False)

    res_pad = so.multivar.fit_pca(x_wide, n_components=6, zero_pad_rank_deficient=True)
    assert res_pad["components"].shape == (6, 6)
    assert res_pad["scores"].shape == (4, 6)
    # Centered 4x6 has numerical rank <= 3 -> trailing components 3..6 are identically 0.0.
    np.testing.assert_array_equal(res_pad["singular_values"][3:], np.zeros(3))
    np.testing.assert_array_equal(res_pad["explained_variance_ratio"][3:], np.zeros(3))
    np.testing.assert_array_equal(res_pad["components"][:, 3:], np.zeros((6, 3)))
    assert abs(float(np.sum(res_pad["explained_variance_ratio"])) - 1.0) <= 1e-12

    # Non-finite rejection.
    x_bad = x_c.copy()
    x_bad[3, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.multivar.fit_pca(x_bad, n_components=2)
