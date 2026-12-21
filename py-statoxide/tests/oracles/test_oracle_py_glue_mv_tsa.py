"""Independent external-ecosystem oracle tests for `so.multivar` & `so.tsa` Python bindings.

Cross-validates all newly exposed `so.multivar` and `so.tsa` Tier-A functions and methods
against independent mature references (`scikit-learn`, `pandas`, `scipy`, `numpy`,
`statsmodels`, and non-homologous textbook derivations) plus Tier-A/B adversarial vectors
(`RowMajor` C-order vs `ColMajor` F-order, `+1e7` shifts, `1e-8`/`1e8` scales, `p > n`,
missing/low-overlap policies, and `NaN`/`Inf` typed errors).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import special as sp_special
from scipy import stats as sp_stats
from sklearn.covariance import ledoit_wolf as sk_ledoit_wolf
from sklearn.cross_decomposition import PLSRegression
from sklearn.mixture import GaussianMixture as SkGaussianMixture
from statsmodels.tsa.arima.model import ARIMA as SmARIMA

import statoxide as so

pytestmark = pytest.mark.oracle


def _schafer_strimmer_lw_ref(x: np.ndarray, *, ddof: int) -> tuple[np.ndarray, float, float]:
    """Independent textbook Ledoit-Wolf / Schafer-Strimmer shrinkage reference."""
    t_obs, p = x.shape
    xc = x - np.mean(x, axis=0, keepdims=True)
    s0 = (xc.T @ xc) / t_obs
    mu0 = float(np.trace(s0)) / p
    delta2_0 = float(np.sum((s0 - mu0 * np.eye(p)) ** 2)) / p
    diff_sq = 0.0
    for row in xc:
        outer = np.outer(row, row)
        diff_sq += float(np.sum((outer - s0) ** 2))
    beta_bar2_0 = diff_sq / (t_obs * t_obs * p)
    scale_ratio = t_obs / (t_obs - ddof)
    shrinkage = (
        1.0 if (p == 1 or delta2_0 <= 0.0) else min(scale_ratio * beta_bar2_0, delta2_0) / delta2_0
    )
    s = scale_ratio * s0
    mu = scale_ratio * mu0
    cov = (1.0 - shrinkage) * s + shrinkage * mu * np.eye(p)
    return cov, float(shrinkage), float(mu)


def _pairwise_nan_lw_ref(
    x: np.ndarray, *, min_periods: int, ddof: int, zero_off_diag: bool
) -> tuple[np.ndarray, float, float]:
    """Independent textbook pairwise-complete NaN Ledoit-Wolf reference with PSD floor."""
    _, p = x.shape
    s = np.zeros((p, p), dtype=float)
    beta_sum = 0.0
    for i in range(p):
        for j in range(i + 1):
            mask = (~np.isnan(x[:, i])) & (~np.isnan(x[:, j]))
            n_ij = int(np.sum(mask))
            if n_ij < min_periods:
                if i == j or not zero_off_diag:
                    raise ValueError("insufficient overlap")
                s[i, j] = s[j, i] = 0.0
                continue
            xi = x[mask, i]
            xj = x[mask, j]
            di = xi - np.mean(xi)
            dj = xj - np.mean(xj)
            prod = di * dj
            raw_sum = float(np.sum(prod))
            s_ij = raw_sum / (n_ij - ddof)
            s[i, j] = s[j, i] = s_ij
            c_ij = raw_sum / n_ij
            v_sum = float(np.sum((prod - c_ij) ** 2))
            v_ij = v_sum / (n_ij**2) if ddof == 0 else (n_ij / ((n_ij - 1) ** 3)) * v_sum
            beta_sum += v_ij if i == j else 2.0 * v_ij
    mu = float(np.trace(s)) / p
    delta2 = float(np.sum((s - mu * np.eye(p)) ** 2)) / p
    beta_bar2 = max(beta_sum / p, 0.0)
    rho0 = 1.0 if (p == 1 or delta2 <= 0.0) else min(beta_bar2, delta2) / delta2
    lam_min = float(np.min(np.linalg.eigvalsh(s)))
    if lam_min < 0.0:
        rho = max(rho0, (-lam_min) / (mu - lam_min)) if mu > 0.0 else 1.0
    else:
        rho = rho0
    cov = (1.0 - rho) * s + rho * mu * np.eye(p)
    return cov, float(rho), float(mu)


def _copula_cdf_ref(family: str, u: float, v: float, *, theta: float | None = None) -> float:
    """Closed-form Archimedean bivariate copula CDF C(u, v) for finite-difference h-func check."""
    if family == "clayton":
        assert theta is not None
        return float((u ** (-theta) + v ** (-theta) - 1.0) ** (-1.0 / theta))
    if family == "gumbel":
        assert theta is not None
        a = ((-math.log(u)) ** theta + (-math.log(v)) ** theta) ** (1.0 / theta)
        return float(math.exp(-a))
    if family == "frank":
        assert theta is not None
        num = math.expm1(-theta * u) * math.expm1(-theta * v)
        den = math.expm1(-theta)
        return float(-math.log1p(num / den) / theta)
    if family == "joe":
        assert theta is not None
        a = (1.0 - u) ** theta
        b = (1.0 - v) ** theta
        return float(1.0 - (a + b - a * b) ** (1.0 / theta))
    raise ValueError(f"unsupported family {family}")


# ============================================================================
# 1. so.multivar: High-Dimensional Covariance & EWMA
# ============================================================================


def test_ewma_cov_vs_pandas_and_adversarial() -> None:
    """Cross-check `so.multivar.ewma_cov` against `pandas.DataFrame.ewm.cov` and limits."""
    rng = np.random.default_rng(202621)
    x = rng.normal(size=(45, 4))
    half_life = 4.5

    cov_c = so.multivar.ewma_cov(np.ascontiguousarray(x), half_life=half_life)
    cov_f = so.multivar.ewma_cov(np.asfortranarray(x), half_life=half_life)
    pd_cov = pd.DataFrame(x).ewm(halflife=half_life, adjust=True).cov().iloc[-4:].to_numpy()

    np.testing.assert_allclose(cov_c, pd_cov, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov_c, cov_f, rtol=1e-14, atol=1e-14)

    # Variance-preserving diagonal shrinkage keeps diagonal unchanged and scales off-diagonals
    alpha = 0.35
    cov_shrunk = so.multivar.ewma_cov(x, half_life=half_life, diag_shrinkage=alpha)
    np.testing.assert_allclose(np.diag(cov_shrunk), np.diag(cov_c), rtol=1e-14, atol=1e-14)
    expected_shrunk = (1.0 - alpha) * cov_c + alpha * np.diag(np.diag(cov_c))
    np.testing.assert_allclose(cov_shrunk, expected_shrunk, rtol=1e-14, atol=1e-14)

    # Infinite half-life limit equals unweighted unbiased sample covariance (ddof=1)
    cov_unweighted = so.multivar.ewma_cov(x, half_life=1e15)
    np.testing.assert_allclose(
        cov_unweighted, np.cov(x, rowvar=False, ddof=1), rtol=1e-11, atol=1e-11
    )

    # Shift invariance (+1e7) and scale equivariance (1e-8, 1e8)
    cov_shift = so.multivar.ewma_cov(x + 1e7, half_life=half_life)
    np.testing.assert_allclose(cov_shift, pd_cov, rtol=1e-7, atol=1e-7)
    for sc in (1e-8, 1e8):
        cov_sc = so.multivar.ewma_cov(x * sc, half_life=half_life)
        np.testing.assert_allclose(cov_sc, pd_cov * (sc * sc), rtol=1e-11, atol=1e-11 * sc * sc)

    # Typed error guards
    x_nan = x.copy()
    x_nan[3, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.multivar.ewma_cov(x_nan, half_life=half_life)
    with pytest.raises(so.StatOxideError):
        so.multivar.ewma_cov(x, half_life=0.0)
    with pytest.raises(so.StatOxideError):
        so.multivar.ewma_cov(x, half_life=half_life, diag_shrinkage=1.5)


def test_ledoit_wolf_ddof_low_rank_and_sample_cov_low_rank_vs_sklearn() -> None:
    """Verify `ledoit_wolf_cov(ddof=...)`, `ledoit_wolf_cov_low_rank`, and `sample_cov_low_rank`."""
    rng = np.random.default_rng(202622)
    # Test both tall (n > p) and high-dimensional wide (p > n) designs
    for n, p in ((80, 7), (24, 50)):
        x = rng.normal(size=(n, p))
        x[:, 1] = 0.7 * x[:, 0] + 0.5 * x[:, 1]

        # ddof=None / ddof=0 vs sklearn.covariance.ledoit_wolf
        sk_cov, sk_shrink = sk_ledoit_wolf(x)
        lw_default = so.multivar.ledoit_wolf_cov(np.ascontiguousarray(x))
        lw_0 = so.multivar.ledoit_wolf_cov(np.asfortranarray(x), ddof=0)
        np.testing.assert_allclose(lw_default["covariance"], sk_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(lw_0["covariance"], sk_cov, rtol=1e-11, atol=1e-11)
        assert math.isclose(lw_default["shrinkage"], float(sk_shrink), rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(lw_0["shrinkage"], float(sk_shrink), rel_tol=1e-11, abs_tol=1e-11)

        # ddof=1 vs independent Schafer-Strimmer textbook reference
        ref_cov1, ref_shrink1, ref_mu1 = _schafer_strimmer_lw_ref(x, ddof=1)
        lw_1 = so.multivar.ledoit_wolf_cov(x, ddof=1)
        np.testing.assert_allclose(lw_1["covariance"], ref_cov1, rtol=1e-11, atol=1e-11)
        assert math.isclose(lw_1["shrinkage"], ref_shrink1, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(lw_1["target_scale"], ref_mu1, rel_tol=1e-11, abs_tol=1e-11)

        # Low-rank Ledoit-Wolf (ddof=None, 0, 1) exact reconstruction parity & C == F order
        lr_c = so.multivar.ledoit_wolf_cov_low_rank(np.ascontiguousarray(x))
        lr_f = so.multivar.ledoit_wolf_cov_low_rank(np.asfortranarray(x), ddof=0)
        assert lr_c["factor"].shape == (n, p)
        recon_0 = lr_c["diag_shift"] * np.eye(p) + lr_c["factor"].T @ lr_c["factor"]
        recon_0f = lr_f["diag_shift"] * np.eye(p) + lr_f["factor"].T @ lr_f["factor"]
        np.testing.assert_allclose(recon_0, sk_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(recon_0f, recon_0, rtol=1e-13, atol=1e-13)
        assert math.isclose(lr_c["shrinkage"], float(sk_shrink), rel_tol=1e-11, abs_tol=1e-11)

        lr_1 = so.multivar.ledoit_wolf_cov_low_rank(x, ddof=1)
        recon_1 = lr_1["diag_shift"] * np.eye(p) + lr_1["factor"].T @ lr_1["factor"]
        np.testing.assert_allclose(recon_1, ref_cov1, rtol=1e-11, atol=1e-11)
        assert math.isclose(lr_1["shrinkage"], ref_shrink1, rel_tol=1e-11, abs_tol=1e-11)

        # Low-rank sample covariance factor B^T B == np.cov(x, rowvar=False, ddof=ddof)
        for ddof in (0, 1):
            b_c = so.multivar.sample_cov_low_rank(np.ascontiguousarray(x), ddof=ddof)
            b_f = so.multivar.sample_cov_low_rank(np.asfortranarray(x), ddof=ddof)
            assert b_c.shape == (n, p)
            np.testing.assert_allclose(
                b_c.T @ b_c, np.cov(x, rowvar=False, ddof=ddof), rtol=1e-11, atol=1e-11
            )
            np.testing.assert_allclose(b_c, b_f, rtol=1e-13, atol=1e-13)

    # Shift (+1e7) and scale (1e-8, 1e8) invariance + error guards
    x_small = rng.normal(size=(30, 5))
    ref_cov0, _, _ = _schafer_strimmer_lw_ref(x_small, ddof=0)
    lr_shift = so.multivar.ledoit_wolf_cov_low_rank(x_small + 1e7)
    recon_shift = lr_shift["diag_shift"] * np.eye(5) + lr_shift["factor"].T @ lr_shift["factor"]
    np.testing.assert_allclose(recon_shift, ref_cov0, rtol=1e-7, atol=1e-7)
    for sc in (1e-8, 1e8):
        b_sc = so.multivar.sample_cov_low_rank(x_small * sc, ddof=1)
        np.testing.assert_allclose(
            b_sc.T @ b_sc,
            np.cov(x_small, rowvar=False, ddof=1) * (sc * sc),
            rtol=1e-11,
            atol=1e-11 * sc * sc,
        )

    x_nan = x_small.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.multivar.ledoit_wolf_cov_low_rank(x_nan)
    with pytest.raises(so.StatOxideError):
        so.multivar.sample_cov_low_rank(x_nan)
    with pytest.raises(so.StatOxideError):
        so.multivar.ledoit_wolf_cov(x_small, ddof=2)


def test_ledoit_wolf_cov_pairwise_nan_vs_reference_and_policies() -> None:
    """Verify `so.multivar.ledoit_wolf_cov_pairwise_nan` on complete, NaN, and low-overlap data."""
    rng = np.random.default_rng(202623)
    x_full = rng.normal(size=(50, 5))
    x_full[:, 2] = 0.8 * x_full[:, 0] - 0.4 * x_full[:, 1] + 0.3 * x_full[:, 2]

    # Complete data: default (ddof=1) matches ledoit_wolf_cov(ddof=1); ddof=0 matches sklearn
    pw_full = so.multivar.ledoit_wolf_cov_pairwise_nan(np.ascontiguousarray(x_full), min_periods=5)
    lw_full_1 = so.multivar.ledoit_wolf_cov(x_full, ddof=1)
    np.testing.assert_allclose(
        pw_full["covariance"], lw_full_1["covariance"], rtol=1e-11, atol=1e-11
    )
    assert math.isclose(pw_full["shrinkage"], lw_full_1["shrinkage"], rel_tol=1e-11, abs_tol=1e-11)

    pw_full_0 = so.multivar.ledoit_wolf_cov_pairwise_nan(x_full, min_periods=5, ddof=0)
    sk_cov, sk_shrink = sk_ledoit_wolf(x_full)
    np.testing.assert_allclose(pw_full_0["covariance"], sk_cov, rtol=1e-11, atol=1e-11)
    assert math.isclose(pw_full_0["shrinkage"], float(sk_shrink), rel_tol=1e-11, abs_tol=1e-11)

    # Pairwise NaN pattern (including C-order == F-order parity and PSD guarantee)
    x_nan = x_full.copy()
    x_nan[:8, 0] = np.nan
    x_nan[10:20, 1] = np.nan
    x_nan[35:, 4] = np.nan
    for ddof in (0, 1):
        res_c = so.multivar.ledoit_wolf_cov_pairwise_nan(
            np.ascontiguousarray(x_nan), min_periods=5, ddof=ddof, low_overlap="error"
        )
        res_f = so.multivar.ledoit_wolf_cov_pairwise_nan(
            np.asfortranarray(x_nan), min_periods=5, ddof=ddof, low_overlap="error"
        )
        ref_cov, ref_shrink, ref_mu = _pairwise_nan_lw_ref(
            x_nan, min_periods=5, ddof=ddof, zero_off_diag=False
        )
        np.testing.assert_allclose(res_c["covariance"], ref_cov, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res_c["covariance"], res_f["covariance"], rtol=1e-13, atol=1e-13)
        assert math.isclose(res_c["shrinkage"], ref_shrink, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(res_c["target_scale"], ref_mu, rel_tol=1e-11, abs_tol=1e-11)
        assert float(np.min(np.linalg.eigvalsh(res_c["covariance"]))) >= -1e-12

    # Low-overlap off-diagonal pair: `error` rejects while `zero_off_diag` zeroes pair (0, 1)
    x_disjoint = rng.normal(size=(20, 3))
    x_disjoint[10:, 0] = np.nan
    x_disjoint[:10, 1] = np.nan
    with pytest.raises(so.StatOxideError):
        so.multivar.ledoit_wolf_cov_pairwise_nan(x_disjoint, min_periods=5, low_overlap="error")
    res_zero = so.multivar.ledoit_wolf_cov_pairwise_nan(
        x_disjoint, min_periods=5, ddof=1, low_overlap="zero_off_diag"
    )
    ref_zcov, ref_zshrink, _ = _pairwise_nan_lw_ref(
        x_disjoint, min_periods=5, ddof=1, zero_off_diag=True
    )
    np.testing.assert_allclose(res_zero["covariance"], ref_zcov, rtol=1e-11, atol=1e-11)
    assert math.isclose(res_zero["shrinkage"], ref_zshrink, rel_tol=1e-11, abs_tol=1e-11)
    assert abs(res_zero["covariance"][0, 1]) <= 1e-14

    # +/-Inf must be rejected; invalid low_overlap raises ValueError
    x_inf = x_full.copy()
    x_inf[2, 2] = np.inf
    with pytest.raises(so.StatOxideError):
        so.multivar.ledoit_wolf_cov_pairwise_nan(x_inf, min_periods=2)
    with pytest.raises(ValueError, match="low_overlap"):
        so.multivar.ledoit_wolf_cov_pairwise_nan(x_full, min_periods=2, low_overlap="unknown")


# ============================================================================
# 2. so.multivar: Copula h_func/h_inv, GMM score_samples, PLS transform_y
# ============================================================================


def test_bivariate_copula_h_func_and_h_inv_vs_scipy_and_derivatives() -> None:
    """Cross-check `bivariate_copula_h_func` & `bivariate_copula_h_inv` across all 7 families."""
    u_arr = np.array([0.12, 0.35, 0.62, 0.88])
    v_arr = np.array([0.20, 0.50, 0.75, 0.40])

    # 1. Independence: h(u|v) = u, h^{-1}(p|v) = p
    np.testing.assert_allclose(
        so.multivar.bivariate_copula_h_func(u_arr, v_arr, family="independence"),
        u_arr,
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        so.multivar.bivariate_copula_h_inv(u_arr, v_arr, family="independence"),
        u_arr,
        rtol=1e-14,
        atol=1e-14,
    )

    # 2. Gaussian copula vs exact SciPy Phi((Phi^{-1}(u) - rho Phi^{-1}(v)) / sqrt(1 - rho^2))
    rho = 0.65
    expected_g = sp_stats.norm.cdf(
        (sp_stats.norm.ppf(u_arr) - rho * sp_stats.norm.ppf(v_arr)) / math.sqrt(1.0 - rho * rho)
    )
    got_g = so.multivar.bivariate_copula_h_func(u_arr, v_arr, family="gaussian", rho=rho)
    np.testing.assert_allclose(got_g, expected_g, rtol=1e-12, atol=1e-12)
    inv_g = so.multivar.bivariate_copula_h_inv(got_g, v_arr, family="gaussian", rho=rho)
    np.testing.assert_allclose(inv_g, u_arr, rtol=1e-12, atol=1e-12)

    # 3. Student-t copula vs exact SciPy t_{df+1} conditional formula
    rho_t, df_t = -0.45, 5.0
    x_t = sp_stats.t.ppf(u_arr, df_t)
    y_t = sp_stats.t.ppf(v_arr, df_t)
    scale_t = np.sqrt((df_t + y_t * y_t) * (1.0 - rho_t * rho_t) / (df_t + 1.0))
    expected_t = sp_stats.t.cdf((x_t - rho_t * y_t) / scale_t, df_t + 1.0)
    got_t = so.multivar.bivariate_copula_h_func(
        u_arr, v_arr, family="student_t", rho=rho_t, df=df_t
    )
    np.testing.assert_allclose(got_t, expected_t, rtol=1e-10, atol=1e-10)
    inv_t = so.multivar.bivariate_copula_h_inv(got_t, v_arr, family="student_t", rho=rho_t, df=df_t)
    np.testing.assert_allclose(inv_t, u_arr, rtol=1e-9, atol=1e-9)

    # 4. Archimedean families (Clayton, Gumbel, Frank, Joe) vs central finite-diff dC(u, v)/dv
    eps = 1e-6
    for family, theta in (("clayton", 2.4), ("gumbel", 2.2), ("frank", -3.5), ("joe", 2.8)):
        h_vals = so.multivar.bivariate_copula_h_func(u_arr, v_arr, family=family, theta=theta)
        fd_vals = np.array(
            [
                (
                    _copula_cdf_ref(family, float(ui), float(vi) + eps, theta=theta)
                    - _copula_cdf_ref(family, float(ui), float(vi) - eps, theta=theta)
                )
                / (2.0 * eps)
                for ui, vi in zip(u_arr, v_arr, strict=True)
            ]
        )
        np.testing.assert_allclose(h_vals, fd_vals, rtol=1e-7, atol=1e-7)
        u_back = so.multivar.bivariate_copula_h_inv(h_vals, v_arr, family=family, theta=theta)
        np.testing.assert_allclose(u_back, u_arr, rtol=1e-8, atol=1e-8)

    # 5. Scalar input, scalar-array broadcast, and direct composition with fit_bivariate_copula
    h_sc = so.multivar.bivariate_copula_h_func(0.4, 0.6, family="clayton", theta=2.0)
    assert isinstance(h_sc, float)
    u_sc = so.multivar.bivariate_copula_h_inv(h_sc, 0.6, family="clayton", theta=2.0)
    assert isinstance(u_sc, float) and math.isclose(u_sc, 0.4, rel_tol=1e-11)

    h_bc = so.multivar.bivariate_copula_h_func(u_arr, 0.5, family="gaussian", rho=0.5)
    assert h_bc.shape == u_arr.shape

    rng = np.random.default_rng(202624)
    z = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.7], [0.7, 1.0]], size=120)
    uv = so.multivar.pseudo_observations(z)
    fit = so.multivar.fit_bivariate_copula(uv[:, 0], uv[:, 1], family="gaussian")
    h_fit = so.multivar.bivariate_copula_h_func(uv[:, 0], uv[:, 1], fit["family"], **fit["params"])
    u_roundtrip = so.multivar.bivariate_copula_h_inv(
        h_fit, uv[:, 1], fit["family"], **fit["params"]
    )
    np.testing.assert_allclose(u_roundtrip, uv[:, 0], rtol=1e-10, atol=1e-10)

    # Missing parameter / invalid inputs
    with pytest.raises(ValueError, match="rho"):
        so.multivar.bivariate_copula_h_func(0.4, 0.6, family="gaussian")
    with pytest.raises(so.StatOxideError):
        so.multivar.bivariate_copula_h_func(1.5, 0.5, family="clayton", theta=2.0)


def test_gmm_score_samples_vs_sklearn_and_scipy() -> None:
    """Cross-check `gmm_score_samples` & `fit_gmm(..., x_new=...)` vs sklearn & SciPy."""
    rng = np.random.default_rng(202625)
    c0 = rng.normal(loc=[-2.5, 0.5, 1.0], scale=[0.6, 0.8, 0.5], size=(70, 3))
    c1 = rng.normal(loc=[2.0, -1.5, -0.5], scale=[0.9, 0.5, 0.7], size=(80, 3))
    x_train = np.vstack([c0, c1])
    x_new = rng.normal(loc=[0.0, 0.0, 0.0], scale=1.5, size=(25, 3))

    for cov_type in ("full", "tied", "diag", "spherical"):
        sk = SkGaussianMixture(
            n_components=2, covariance_type=cov_type, random_state=42, n_init=3
        ).fit(x_train)
        sk_scores = sk.score_samples(x_new)

        # Convert sklearn covariance layouts to StatOxide's canonical (K, p, p) stack
        k, p = sk.means_.shape
        if cov_type == "full":
            cov_stack = sk.covariances_
        elif cov_type == "tied":
            cov_stack = np.broadcast_to(sk.covariances_, (k, p, p)).copy()
        elif cov_type == "diag":
            cov_stack = np.array([np.diag(sk.covariances_[j]) for j in range(k)])
        else:
            cov_stack = np.array([sk.covariances_[j] * np.eye(p) for j in range(k)])

        so_scores_c = so.multivar.gmm_score_samples(
            np.ascontiguousarray(x_new), sk.weights_, sk.means_, cov_stack, cov_type=cov_type
        )
        so_scores_f = so.multivar.gmm_score_samples(
            np.asfortranarray(x_new), sk.weights_, sk.means_, cov_stack, cov_type=cov_type
        )
        np.testing.assert_allclose(so_scores_c, sk_scores, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(so_scores_c, so_scores_f, rtol=1e-13, atol=1e-13)

        # Independent SciPy logsumexp(log w_k + log N(x | mu_k, Sigma_k)) check
        comp_logp = np.column_stack(
            [
                math.log(float(sk.weights_[j]))
                + sp_stats.multivariate_normal.logpdf(x_new, mean=sk.means_[j], cov=cov_stack[j])
                for j in range(k)
            ]
        )
        scipy_scores = sp_special.logsumexp(comp_logp, axis=1)
        np.testing.assert_allclose(so_scores_c, scipy_scores, rtol=1e-11, atol=1e-11)

        # Consistency between fit_gmm(x_new=...) and standalone gmm_score_samples
        fit = so.multivar.fit_gmm(x_train, n_components=2, cov_type=cov_type, seed=42, x_new=x_new)
        re_scored = so.multivar.gmm_score_samples(
            x_new, fit["weights"], fit["means"], fit["covariances"], cov_type=fit["cov_type"]
        )
        np.testing.assert_allclose(
            fit["new_sample_log_likelihood"], re_scored, rtol=1e-12, atol=1e-12
        )

    # Error validation
    with pytest.raises(ValueError, match="sum to 1.0"):
        so.multivar.gmm_score_samples(
            x_new, [0.2, 0.2], np.zeros((2, 3)), np.broadcast_to(np.eye(3), (2, 3, 3))
        )
    x_bad = x_new.copy()
    x_bad[0, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.multivar.gmm_score_samples(
            x_bad, [0.5, 0.5], np.zeros((2, 3)), np.broadcast_to(np.eye(3), (2, 3, 3))
        )


def test_pls_transform_y_vs_sklearn() -> None:
    """Cross-check `so.multivar.fit_pls(..., y_new=...)` (`PlsRegression::transform_y`) vs sklearn."""
    rng = np.random.default_rng(202626)
    n, p, q = 90, 6, 3
    latent = rng.normal(size=(n, 2))
    x = latent @ rng.normal(size=(2, p)) + 0.25 * rng.normal(size=(n, p))
    y = latent @ rng.normal(size=(2, q)) + 0.25 * rng.normal(size=(n, q))
    x_new = rng.normal(size=(15, p))
    y_new = rng.normal(size=(15, q))

    for scale in (True, False):
        fit_c = so.multivar.fit_pls(
            np.ascontiguousarray(x),
            np.ascontiguousarray(y),
            n_components=2,
            scale=scale,
            x_new=np.ascontiguousarray(x_new),
            y_new=np.ascontiguousarray(y_new),
        )
        fit_f = so.multivar.fit_pls(
            np.asfortranarray(x),
            np.asfortranarray(y),
            n_components=2,
            scale=scale,
            x_new=np.asfortranarray(x_new),
            y_new=np.asfortranarray(y_new),
        )
        np.testing.assert_allclose(
            fit_c["transformed_y"], fit_f["transformed_y"], rtol=1e-13, atol=1e-13
        )

        # Exact mathematical identity: U_new = ((Y_new - y_mean) / y_std) @ y_rotations
        y_scaled = (y_new - fit_c["y_mean"]) / fit_c["y_std"]
        expected_u = y_scaled @ fit_c["y_rotations"]
        np.testing.assert_allclose(fit_c["transformed_y"], expected_u, rtol=1e-12, atol=1e-12)

        # Cross-check against sklearn.cross_decomposition.PLSRegression.transform(X_new, Y_new).
        # Note: sklearn checks squared norm ||w - w_old||^2 < tol, so tol=1e-24 matches our
        # unsquared L2 norm tolerance tol=1e-12.
        sk_pls = PLSRegression(n_components=2, scale=scale, max_iter=500, tol=1e-24).fit(x, y)
        sk_x_scores, sk_y_scores = sk_pls.transform(x_new, y_new)
        # Align each component sign against sklearn's NIPALS sign convention
        for comp in range(2):
            sign = (
                1.0
                if float(np.dot(fit_c["transformed"][:, comp], sk_x_scores[:, comp])) >= 0.0
                else -1.0
            )
            np.testing.assert_allclose(
                sign * fit_c["transformed_y"][:, comp],
                sk_y_scores[:, comp],
                rtol=1e-12,
                atol=1e-12,
            )

    fit_no_y_new = so.multivar.fit_pls(x, y, n_components=2)
    assert fit_no_y_new["transformed_y"] is None


# ============================================================================
# 3. so.tsa: Stationarity, Hannan-Rissanen ARMA, and Time-Series Bootstraps
# ============================================================================


def test_is_ar_stationary_vs_numpy_polynomial_roots() -> None:
    """Cross-check `so.tsa.is_ar_stationary` against `numpy.roots` characteristic root modulus."""

    def numpy_root_oracle(phi: list[float]) -> bool:
        if any(not math.isfinite(v) for v in phi):
            return False
        trimmed = list(phi)
        while trimmed and trimmed[-1] == 0.0:
            trimmed.pop()
        if not trimmed:
            return True
        # Phi(z) = 1 - phi_1 z - ... - phi_p z^p = 0; highest-degree coeff first for np.roots
        coeffs = [-c for c in reversed(trimmed)] + [1.0]
        roots = np.roots(coeffs)
        return bool(np.all(np.abs(roots) > 1.0 + 1e-12))

    cases: list[list[float]] = [
        [],
        [0.0, 0.0],
        [0.65],
        [-0.8],
        [0.5, -0.2],
        [0.5, -0.2, 0.0, 0.0],
        [0.4, 0.17, -0.06],
        [1.0],
        [-1.0],
        [1.2, -0.2],
        [0.7, 0.3],
        [0.0, -1.0],
        [1.0, -1.0],
        [1.6, -1.76, 0.605],
    ]
    for phi in cases:
        got = so.tsa.is_ar_stationary(np.array(phi, dtype=float))
        assert got is numpy_root_oracle(phi), f"mismatch on phi={phi}"

    assert so.tsa.is_ar_stationary([0.5, float("nan")]) is False
    assert so.tsa.is_ar_stationary([float("inf")]) is False


def test_hannan_rissanen_arma_vs_numpy_two_stage_and_statsmodels() -> None:
    """Cross-check `so.tsa.hannan_rissanen_arma` vs independent NumPy QR/OLS and statsmodels."""
    rng = np.random.default_rng(202627)
    n = 1500
    eps = rng.normal(size=n)
    y = np.zeros(n, dtype=float)
    for t in range(1, n):
        y[t] = 0.4 + 0.62 * y[t - 1] + eps[t] - 0.35 * eps[t - 1]

    fit = so.tsa.hannan_rissanen_arma(y, p=1, q=1, enforce_stability=False)
    assert fit["ar"].shape == (1,)
    assert fit["ma"].shape == (1,)
    assert fit["residuals"].shape == (n,)

    # Independent NumPy two-stage Hannan-Rissanen reference
    y_mean = float(np.mean(y))
    z = y - y_mean
    m = min(max(1 + 1 + 4, math.ceil(math.log(n)) + 2), n // 3)
    x_m = np.column_stack([z[m - 1 - k : n - 1 - k] for k in range(m)])
    ar_long, *_ = np.linalg.lstsq(x_m, z[m:], rcond=None)
    e_hat = z[m:] - x_m @ ar_long
    x2 = np.column_stack([z[m : n - 1], e_hat[:-1]])
    coef2, *_ = np.linalg.lstsq(x2, z[m + 1 :], rcond=None)

    np.testing.assert_allclose(fit["ar"], coef2[:1], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(fit["ma"], coef2[1:], rtol=1e-11, atol=1e-11)
    expected_intercept = y_mean * (1.0 - float(coef2[0]))
    assert math.isclose(fit["intercept"], expected_intercept, rel_tol=1e-11, abs_tol=1e-11)

    # Agreement with statsmodels exact ARIMA(1, 0, 1) MLE within statistical estimation tolerance
    sm_res = SmARIMA(y, order=(1, 0, 1)).fit()
    assert abs(float(fit["ar"][0]) - float(sm_res.arparams[0])) < 0.05
    assert abs(float(fit["ma"][0]) - float(sm_res.maparams[0])) < 0.05
    assert abs(float(fit["sigma2"]) - float(sm_res.params[-1])) < 0.08

    # Pure AR(2) exact OLS parity and (0, 0) white-noise mean/variance parity
    fit_ar2 = so.tsa.hannan_rissanen_arma(y, p=2, q=0, enforce_stability=False)
    x_ar2 = np.column_stack([z[1:-1], z[:-2]])
    ref_ar2, *_ = np.linalg.lstsq(x_ar2, z[2:], rcond=None)
    np.testing.assert_allclose(fit_ar2["ar"], ref_ar2, rtol=1e-11, atol=1e-11)
    assert fit_ar2["ma"].size == 0

    fit_00 = so.tsa.hannan_rissanen_arma(y, p=0, q=0, enforce_stability=True)
    assert math.isclose(fit_00["intercept"], y_mean, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(fit_00["sigma2"], float(np.var(y, ddof=0)), rel_tol=1e-12, abs_tol=1e-12)

    # Stability enforcement on explosive series
    explosive = np.zeros(120, dtype=float)
    for t in range(1, 120):
        explosive[t] = 1.03 * explosive[t - 1] + 0.1 * math.sin(float(t))
    stable = so.tsa.hannan_rissanen_arma(explosive, p=2, q=1, enforce_stability=True)
    assert so.tsa.is_ar_stationary(stable["ar"]) is True
    assert so.tsa.is_ar_stationary(-stable["ma"]) is True

    # Shift (+1e7) and scale (1e-8, 1e8) invariance + typed errors
    y_sub = y[:120]
    base_sub = so.tsa.hannan_rissanen_arma(y_sub, p=1, q=1, enforce_stability=True)
    shift_sub = so.tsa.hannan_rissanen_arma(y_sub + 1e7, p=1, q=1, enforce_stability=True)
    np.testing.assert_allclose(shift_sub["ar"], base_sub["ar"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(shift_sub["ma"], base_sub["ma"], rtol=1e-7, atol=1e-7)
    for sc in (1e-8, 1e8):
        sc_sub = so.tsa.hannan_rissanen_arma(y_sub * sc, p=1, q=1, enforce_stability=True)
        np.testing.assert_allclose(sc_sub["ar"], base_sub["ar"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(sc_sub["ma"], base_sub["ma"], rtol=1e-11, atol=1e-11)

    with pytest.raises(so.StatOxideError):
        so.tsa.hannan_rissanen_arma([1.0, 2.0, 3.0, 4.0], p=2, q=1)
    y_nan = y_sub.copy()
    y_nan[5] = np.nan
    with pytest.raises(so.StatOxideError):
        so.tsa.hannan_rissanen_arma(y_nan, p=1, q=1)


def test_time_series_block_bootstraps_invariants_and_ci_parity() -> None:
    """Verify `circular_block_bootstrap`, `moving_block_bootstrap`, and `stationary_bootstrap`."""
    rng = np.random.default_rng(202628)
    n = 40
    n_boot = 600
    block_len = 5
    avg_block_len = 5.0
    seed = 777
    x = rng.normal(loc=1.5, scale=0.8, size=n)

    # 1. Circular Block Bootstrap: shape, determinism, wrap-around blocks, uniform coverage, CI parity
    cbb = so.tsa.circular_block_bootstrap(n, block_len=block_len, n_boot=n_boot, seed=seed)
    cbb_rep = so.tsa.circular_block_bootstrap(n, block_len=block_len, n_boot=n_boot, seed=seed)
    assert cbb.shape == (n_boot, n)
    assert cbb.dtype == np.int64
    np.testing.assert_array_equal(cbb, cbb_rep)
    assert int(cbb.min()) >= 0 and int(cbb.max()) < n

    for start in range(0, n, block_len):
        end = min(start + block_len, n)
        if end - start > 1:
            expected_next = (cbb[:, start : end - 1] + 1) % n
            np.testing.assert_array_equal(cbb[:, start + 1 : end], expected_next)

    counts_cbb = np.bincount(cbb.ravel(), minlength=n)
    chi2_stat = sp_stats.chisquare(counts_cbb)
    assert float(chi2_stat.pvalue) > 1e-3

    cbb_ci = so.tsa.circular_block_bootstrap_mean_ci(
        x, block_len=block_len, n_boot=n_boot, seed=seed
    )
    np.testing.assert_allclose(x[cbb].mean(axis=1), cbb_ci["replicates"], rtol=1e-13, atol=1e-13)

    # 2. Moving Block Bootstrap: non-wrapping contiguous blocks + exact mean_ci parity
    mbb = so.tsa.moving_block_bootstrap(n, block_len=block_len, n_boot=n_boot, seed=seed)
    assert mbb.shape == (n_boot, n)
    assert mbb.dtype == np.int64
    assert int(mbb.min()) >= 0 and int(mbb.max()) < n
    for start in range(0, n, block_len):
        end = min(start + block_len, n)
        assert int(mbb[:, start].max()) <= n - block_len
        if end - start > 1:
            np.testing.assert_array_equal(mbb[:, start + 1 : end], mbb[:, start : end - 1] + 1)

    mbb_ci = so.tsa.moving_block_bootstrap_mean_ci(x, block_len=block_len, n_boot=n_boot, seed=seed)
    np.testing.assert_allclose(x[mbb].mean(axis=1), mbb_ci["replicates"], rtol=1e-13, atol=1e-13)

    # 3. Stationary Bootstrap: geometric continuation rate & exact mean_ci parity
    sb = so.tsa.stationary_bootstrap(n, avg_block_len=avg_block_len, n_boot=n_boot, seed=seed)
    assert sb.shape == (n_boot, n)
    assert sb.dtype == np.int64
    assert int(sb.min()) >= 0 and int(sb.max()) < n

    # Step t -> t+1 continues modulo n with probability (1 - 1/L) + (1/L)*(1/n)
    is_cont = sb[:, 1:] == ((sb[:, :-1] + 1) % n)
    emp_cont = float(np.mean(is_cont))
    p_restart = 1.0 / avg_block_len
    expected_cont = (1.0 - p_restart) + p_restart / n
    assert abs(emp_cont - expected_cont) < 0.02

    sb_ci = so.tsa.stationary_bootstrap_mean_ci(
        x, avg_block_len=avg_block_len, n_boot=n_boot, seed=seed
    )
    np.testing.assert_allclose(x[sb].mean(axis=1), sb_ci["replicates"], rtol=1e-13, atol=1e-13)

    # Typed error guards on invalid parameters
    for bad_call in (
        lambda: so.tsa.circular_block_bootstrap(0, block_len=2, n_boot=10),
        lambda: so.tsa.circular_block_bootstrap(10, block_len=0, n_boot=10),
        lambda: so.tsa.circular_block_bootstrap(10, block_len=11, n_boot=10),
        lambda: so.tsa.moving_block_bootstrap(10, block_len=12, n_boot=10),
        lambda: so.tsa.stationary_bootstrap(10, avg_block_len=0.5, n_boot=10),
        lambda: so.tsa.stationary_bootstrap(10, avg_block_len=3.0, n_boot=0),
    ):
        with pytest.raises(so.StatOxideError):
            bad_call()
