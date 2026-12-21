"""Independent external-ecosystem oracle tests for all 16 `so.stats` Tier-A scalar & 1D bindings.

Cross-checks StatOxide's thin zero-copy Python bindings for:
  - `mean`, `variance`, `std_dev`, `median`, `iqr`, `mad`, `mean_abs_dev`
  - `quantile_sorted`, `winsorize_bounds`, `zscore`, `weighted_zscore`, `rank_gauss`
  - `covariance`, `ols_1d`, `wls_1d`, `statistical_power`

against independent mature scientific-Python references (`numpy`, `scipy.stats`, `statsmodels`)
across standard workloads, parameter options, adversarial numerical boundaries (`+1e7`/`+1e8`
shifts, `1e-140`/`1e140` scales, ties, zero weights, `n=2`), and typed `StatOxideError` checks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sp_stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.weightstats import DescrStatsW

import statoxide as so

pytestmark = pytest.mark.oracle

_HF_METHODS: tuple[tuple[str, str], ...] = (
    ("r1", "inverted_cdf"),
    ("r2", "averaged_inverted_cdf"),
    ("r3", "closest_observation"),
    ("r4", "interpolated_inverted_cdf"),
    ("r5", "hazen"),
    ("r6", "weibull"),
    ("r7", "linear"),
    ("r8", "median_unbiased"),
    ("r9", "normal_unbiased"),
)


def test_mean_variance_std_dev_median_vs_numpy() -> None:
    """Verify `mean`, `variance`, `std_dev`, and `median` against NumPy and adversarial shifts."""
    rng = np.random.default_rng(20260701)
    x_odd = rng.normal(loc=3.5, scale=2.2, size=81)
    x_even = rng.normal(loc=-1.2, scale=0.8, size=64)

    for arr in (x_odd, x_even, np.array([1.0, 2.0, 2.0, 4.0, 10.0])):
        np.testing.assert_allclose(so.stats.mean(arr), float(np.mean(arr)), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            so.stats.median(arr), float(np.median(arr)), rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            so.stats.variance(arr), float(np.var(arr, ddof=1)), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            so.stats.std_dev(arr), float(np.std(arr, ddof=1)), rtol=1e-13, atol=1e-13
        )
        for ddof in (0, 1, 2):
            np.testing.assert_allclose(
                so.stats.variance(arr, ddof=ddof),
                float(np.var(arr, ddof=ddof)),
                rtol=1e-13,
                atol=1e-13,
            )
            np.testing.assert_allclose(
                so.stats.std_dev(arr, ddof=ddof),
                float(np.std(arr, ddof=ddof)),
                rtol=1e-13,
                atol=1e-13,
            )

    # Shift invariance (+1e7) and scale equivariance (1e-140, 1e140)
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    shifted = base + 1e7
    np.testing.assert_allclose(so.stats.mean(shifted), 1e7 + 3.0, rtol=1e-14, atol=1e-9)
    np.testing.assert_allclose(so.stats.variance(shifted, ddof=1), 2.5, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        so.stats.std_dev(shifted, ddof=1), math.sqrt(2.5), rtol=1e-13, atol=1e-13
    )

    for scale in (1e-140, 1e140):
        scaled = base * scale
        np.testing.assert_allclose(
            so.stats.std_dev(scaled, ddof=1), math.sqrt(2.5) * scale, rtol=1e-13, atol=0.0
        )
        np.testing.assert_allclose(
            so.stats.variance(scaled, ddof=1), 2.5 * (scale**2), rtol=1e-13, atol=0.0
        )

    # Constant & singleton boundaries
    assert so.stats.mean([42.0]) == 42.0
    assert so.stats.median([42.0]) == 42.0
    assert so.stats.variance([7.0, 7.0, 7.0], ddof=1) == 0.0
    assert so.stats.std_dev([7.0, 7.0, 7.0], ddof=1) == 0.0

    # Typed StatOxideError validation on empty, ddof >= n, NaN, Inf
    for fn in (so.stats.mean, so.stats.median):
        with pytest.raises(so.StatOxideError):
            fn([])
        with pytest.raises(so.StatOxideError):
            fn([1.0, float("nan")])
        with pytest.raises(so.StatOxideError):
            fn([1.0, float("inf")])

    for fn in (so.stats.variance, so.stats.std_dev):
        with pytest.raises(so.StatOxideError):
            fn([1.0], ddof=1)
        with pytest.raises(so.StatOxideError):
            fn([1.0, float("nan")], ddof=0)


def test_iqr_mad_mean_abs_dev_vs_scipy_and_numpy() -> None:
    """Verify `iqr`, `mad`, and `mean_abs_dev` against SciPy and NumPy."""
    x = np.array([1.2, -3.5, 0.0, 2.7, 2.7, 5.1, 8.9, 13.4, -0.4, 4.2, 6.6, 10.0, 3.3])

    # Default R7 IQR vs scipy.stats.iqr
    np.testing.assert_allclose(so.stats.iqr(x), float(sp_stats.iqr(x)), rtol=1e-13, atol=1e-13)
    for so_method, np_method in _HF_METHODS:
        expected_iqr = float(
            np.quantile(x, 0.75, method=np_method) - np.quantile(x, 0.25, method=np_method)
        )
        np.testing.assert_allclose(
            so.stats.iqr(x, method=so_method),
            expected_iqr,
            rtol=1e-13,
            atol=1e-13,
            err_msg=f"iqr({so_method})",
        )

    # MAD (default normal-scaled and unscaled) vs scipy.stats.median_abs_deviation
    np.testing.assert_allclose(
        so.stats.mad(x),
        float(sp_stats.median_abs_deviation(x, scale="normal")),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        so.stats.mad(x, scale_to_normal=False),
        float(sp_stats.median_abs_deviation(x, scale=1.0)),
        rtol=1e-13,
        atol=1e-13,
    )

    # Mean absolute deviation vs NumPy + dyadic shift & extreme-scale checks
    expected_mad_mean = float(np.mean(np.abs(x - np.mean(x))))
    np.testing.assert_allclose(so.stats.mean_abs_dev(x), expected_mad_mean, rtol=1e-13, atol=1e-13)
    base_dyadic = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    np.testing.assert_allclose(
        so.stats.mean_abs_dev(base_dyadic + 1e7), 2.4, rtol=1e-13, atol=1e-13
    )
    for scale in (1e-140, 1e140):
        np.testing.assert_allclose(
            so.stats.mean_abs_dev(x * scale), expected_mad_mean * scale, rtol=1e-12, atol=0.0
        )

    assert so.stats.mad([5.0, 5.0, 5.0]) == 0.0
    assert so.stats.mean_abs_dev([5.0]) == 0.0

    with pytest.raises(ValueError):
        so.stats.iqr(x, method="invalid")
    for fn in (so.stats.iqr, so.stats.mad, so.stats.mean_abs_dev):
        with pytest.raises(so.StatOxideError):
            fn([])
        with pytest.raises(so.StatOxideError):
            fn([1.0, float("nan"), 3.0])


def test_quantile_sorted_and_winsorize_bounds_vs_numpy() -> None:
    """Verify `quantile_sorted` (O(1) pre-sorted) and `winsorize_bounds` across R1..R9."""
    x = np.array([1.2, -3.5, 0.0, 2.7, 2.7, 5.1, 8.9, 13.4, -0.4, 4.2, 6.6, 10.0, 3.3])
    sorted_x = np.sort(x)
    probs = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)

    for so_method, np_method in _HF_METHODS:
        for q in probs:
            expected_q = float(np.quantile(sorted_x, q, method=np_method))
            np.testing.assert_allclose(
                so.stats.quantile_sorted(sorted_x, q, method=so_method),
                expected_q,
                rtol=1e-13,
                atol=1e-13,
                err_msg=f"quantile_sorted({so_method}, q={q})",
            )

        lo, hi = so.stats.winsorize_bounds(x, 0.1, 0.9, method=so_method)
        exp_lo = float(np.quantile(x, 0.1, method=np_method))
        exp_hi = float(np.quantile(x, 0.9, method=np_method))
        np.testing.assert_allclose(lo, exp_lo, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(hi, exp_hi, rtol=1e-13, atol=1e-13)
        assert lo <= hi

    # Default method check and boundary equal bounds
    lo_eq, hi_eq = so.stats.winsorize_bounds(x, 0.5, 0.5)
    np.testing.assert_allclose(lo_eq, float(np.median(x)), rtol=1e-14, atol=1e-14)
    assert lo_eq == hi_eq

    # Precondition & validation checks for quantile_sorted
    with pytest.raises(so.StatOxideError):
        so.stats.quantile_sorted([10.0, 5.0, 1.0], 0.5)
    with pytest.raises(so.StatOxideError):
        so.stats.quantile_sorted([], 0.5)
    with pytest.raises(so.StatOxideError):
        so.stats.quantile_sorted(sorted_x, -0.01)
    with pytest.raises(so.StatOxideError):
        so.stats.quantile_sorted(sorted_x, 1.01)
    with pytest.raises(so.StatOxideError):
        so.stats.quantile_sorted([1.0, float("nan"), 3.0], 0.5)
    with pytest.raises(ValueError):
        so.stats.quantile_sorted(sorted_x, 0.5, method="bad")

    # Validation checks for winsorize_bounds
    with pytest.raises(so.StatOxideError):
        so.stats.winsorize_bounds(x, 0.8, 0.2)
    with pytest.raises(so.StatOxideError):
        so.stats.winsorize_bounds(x, -0.1, 0.9)
    with pytest.raises(so.StatOxideError):
        so.stats.winsorize_bounds(x, 0.1, 1.1)
    with pytest.raises(so.StatOxideError):
        so.stats.winsorize_bounds([], 0.1, 0.9)


def test_zscore_weighted_zscore_and_rank_gauss_vs_scipy_numpy_statsmodels() -> None:
    """Verify `zscore`, `weighted_zscore`, and `rank_gauss` against SciPy/NumPy/statsmodels."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 12.5, -3.2])

    # Unweighted zscore (default ddof=0 and ddof=1) vs scipy.stats.zscore
    np.testing.assert_allclose(
        so.stats.zscore(x), sp_stats.zscore(x, ddof=0), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        so.stats.zscore(x, ddof=1), sp_stats.zscore(x, ddof=1), rtol=1e-13, atol=1e-13
    )

    # Shift (dyadic-exact base) and extreme-scale invariance for zscore
    x_dyadic = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 12.5, -3.25])
    z_dyadic_ref = sp_stats.zscore(x_dyadic, ddof=1)
    np.testing.assert_allclose(
        so.stats.zscore(x_dyadic + 1e7, ddof=1), z_dyadic_ref, rtol=1e-13, atol=1e-13
    )
    z_ref = sp_stats.zscore(x, ddof=1)
    for scale in (1e-140, 1e140):
        np.testing.assert_allclose(
            so.stats.zscore(x * scale, ddof=1), z_ref, rtol=1e-12, atol=1e-12
        )

    # Weighted zscore: population weights vs statsmodels DescrStatsW(ddof=0)
    w = np.array([1.0, 2.5, 0.0, 3.0, 1.5, 4.0, 2.0])
    dsw = DescrStatsW(x, weights=w, ddof=0)
    expected_wz_pop = (x - float(dsw.mean)) / float(dsw.std)
    np.testing.assert_allclose(
        so.stats.weighted_zscore(x, w), expected_wz_pop, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        so.stats.weighted_zscore(x, w, reliability_weights=False),
        expected_wz_pop,
        rtol=1e-13,
        atol=1e-13,
    )

    # Weighted zscore: Kish reliability weights vs numpy.cov(aweights=w, ddof=1)
    w_mean = float(np.average(x, weights=w))
    kish_sd = math.sqrt(float(np.cov(x, aweights=w, ddof=1)))
    expected_wz_rel = (x - w_mean) / kish_sd
    np.testing.assert_allclose(
        so.stats.weighted_zscore(x, w, reliability_weights=True),
        expected_wz_rel,
        rtol=1e-13,
        atol=1e-13,
    )

    # Rank-Gauss across all 5 tie methods vs scipy.stats.norm.ppf(rankdata(x) / (n + 1))
    x_tied = np.array([10.0, 30.0, 20.0, 20.0, 40.0, -5.0, 20.0])
    for method in ("average", "min", "max", "dense", "ordinal"):
        ranks = sp_stats.rankdata(x_tied, method=method)
        expected_rg = sp_stats.norm.ppf(ranks / (len(x_tied) + 1.0))
        np.testing.assert_allclose(
            so.stats.rank_gauss(x_tied, method=method),
            expected_rg,
            rtol=1e-13,
            atol=1e-13,
            err_msg=f"rank_gauss({method})",
        )

    # Odd symmetry & exact 0.0 at median rank
    rg_pos = so.stats.rank_gauss([3.0, 1.0, 2.0, 2.0, 5.0], method="average")
    rg_neg = so.stats.rank_gauss([-3.0, -1.0, -2.0, -2.0, -5.0], method="average")
    np.testing.assert_array_equal(rg_pos, -rg_neg)
    assert so.stats.rank_gauss([3.0, 1.0, 2.0, 4.0, 5.0])[0] == 0.0

    # Validation errors
    with pytest.raises(so.StatOxideError):
        so.stats.zscore([5.0, 5.0, 5.0], ddof=1)
    with pytest.raises(so.StatOxideError):
        so.stats.zscore([1.0, float("nan")])
    with pytest.raises(so.StatOxideError):
        so.stats.weighted_zscore([1.0, 2.0, 3.0], [1.0, -1.0, 1.0])
    with pytest.raises(so.StatOxideError):
        so.stats.weighted_zscore([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    with pytest.raises(so.StatOxideError):
        so.stats.weighted_zscore([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], reliability_weights=True)
    with pytest.raises(so.StatOxideError):
        so.stats.weighted_zscore([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        so.stats.rank_gauss(x_tied, method="invalid")
    with pytest.raises(so.StatOxideError):
        so.stats.rank_gauss([])


def test_covariance_ols_1d_and_wls_1d_vs_numpy_scipy_statsmodels() -> None:
    """Verify `covariance`, `ols_1d`, and `wls_1d` against NumPy, SciPy, and statsmodels."""
    rng = np.random.default_rng(20260702)
    n = 60
    x = rng.normal(loc=2.0, scale=1.5, size=n)
    y = -1.25 + 2.4 * x + rng.normal(scale=0.7, size=n)

    # Scalar covariance (ddof=1 default and ddof=0) vs np.cov
    np.testing.assert_allclose(
        so.stats.covariance(x, y), float(np.cov(x, y, ddof=1)[0, 1]), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        so.stats.covariance(x, y, ddof=0),
        float(np.cov(x, y, ddof=0)[0, 1]),
        rtol=1e-13,
        atol=1e-13,
    )
    # Cross-scale 1e-140 * 1e140 and dyadic-exact +1e8 shift invariance
    cov_ref = float(np.cov(x, y, ddof=1)[0, 1])
    np.testing.assert_allclose(
        so.stats.covariance(x * 1e-140, y * 1e140, ddof=1), cov_ref, rtol=1e-12, atol=1e-12
    )
    xd = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    yd = np.array([2.5, 4.0, 5.25, 8.75, 9.5])
    cov_dyadic_ref = float(np.cov(xd, yd, ddof=1)[0, 1])
    np.testing.assert_allclose(
        so.stats.covariance(xd + 1e8, yd + 1e8, ddof=1), cov_dyadic_ref, rtol=1e-12, atol=1e-12
    )
    assert so.stats.covariance(np.full(n, 3.0), y, ddof=1) == 0.0

    # ols_1d vs scipy.stats.linregress and statsmodels.OLS
    ols = so.stats.ols_1d(x, y)
    lr = sp_stats.linregress(x, y)
    sm_ols = sm.OLS(y, sm.add_constant(x)).fit()
    np.testing.assert_allclose(ols["slope"], float(lr.slope), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ols["intercept"], float(lr.intercept), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ols["r_squared"], float(lr.rvalue**2), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ols["slope"], float(sm_ols.params[1]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ols["intercept"], float(sm_ols.params[0]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ols["r_squared"], float(sm_ols.rsquared), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        ols["residual_se"], math.sqrt(float(sm_ols.mse_resid)), rtol=1e-13, atol=1e-13
    )
    assert ols["n_obs"] == n

    # n == 2 gives NaN residual_se; constant y gives slope=0, r_squared=1
    ols2 = so.stats.ols_1d([1.0, 3.0], [2.0, 6.0])
    np.testing.assert_allclose(ols2["slope"], 2.0, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(ols2["intercept"], 0.0, rtol=1e-14, atol=1e-14)
    assert math.isnan(ols2["residual_se"])
    assert ols2["n_obs"] == 2

    # wls_1d vs statsmodels.WLS (strictly positive weights and zero-weight exclusion)
    w_pos = rng.uniform(0.5, 4.0, size=n)
    wls_pos = so.stats.wls_1d(x, y, w_pos)
    sm_wls_pos = sm.WLS(y, sm.add_constant(x), weights=w_pos).fit()
    np.testing.assert_allclose(
        wls_pos["slope"], float(sm_wls_pos.params[1]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_pos["intercept"], float(sm_wls_pos.params[0]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_pos["r_squared"], float(sm_wls_pos.rsquared), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_pos["residual_se"], math.sqrt(float(sm_wls_pos.mse_resid)), rtol=1e-12, atol=1e-12
    )
    assert wls_pos["n_obs"] == n

    w_zero = w_pos.copy()
    w_zero[::5] = 0.0
    mask = w_zero > 0.0
    wls_zero = so.stats.wls_1d(x, y, w_zero)
    sm_wls_zero = sm.WLS(y[mask], sm.add_constant(x[mask]), weights=w_zero[mask]).fit()
    np.testing.assert_allclose(
        wls_zero["slope"], float(sm_wls_zero.params[1]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_zero["intercept"], float(sm_wls_zero.params[0]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_zero["r_squared"], float(sm_wls_zero.rsquared), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        wls_zero["residual_se"], math.sqrt(float(sm_wls_zero.mse_resid)), rtol=1e-12, atol=1e-12
    )
    assert wls_zero["n_obs"] == int(np.sum(mask))

    # Validation errors
    with pytest.raises(so.StatOxideError):
        so.stats.covariance([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(so.StatOxideError):
        so.stats.ols_1d([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(so.StatOxideError):
        so.stats.ols_1d([1.0, float("nan")], [1.0, 2.0])
    with pytest.raises(so.StatOxideError):
        so.stats.wls_1d(x[:4], y[:4], [1.0, -0.5, 1.0, 1.0])
    with pytest.raises(so.StatOxideError):
        so.stats.wls_1d(x[:4], y[:4], [1.0, 0.0, 0.0, 0.0])


def test_statistical_power_vs_scipy_and_statsmodels() -> None:
    """Verify `statistical_power` against `scipy.stats.norm` and `statsmodels.NormalIndPower`."""
    power_sm = NormalIndPower()
    for effect, se, alpha in (
        (0.0, 0.25, 0.05),
        (0.5, 0.2, 0.05),
        (-0.5, 0.2, 0.05),
        (1.2, 0.4, 0.01),
        (0.15, 0.3, 0.10),
    ):
        got = so.stats.statistical_power(effect, se, alpha=alpha)
        z_crit = float(sp_stats.norm.isf(0.5 * alpha))
        mu = abs(effect) / se
        ref_scipy = float(sp_stats.norm.sf(z_crit - mu) + sp_stats.norm.sf(z_crit + mu))
        np.testing.assert_allclose(got, ref_scipy, rtol=1e-13, atol=1e-14)
        if effect != 0.0:
            ref_sm = float(power_sm.power(effect_size=mu, nobs1=2.0, alpha=alpha, ratio=1.0))
            np.testing.assert_allclose(got, ref_sm, rtol=1e-12, atol=1e-13)

    # Default alpha=0.05, exact null, sign symmetry, and scale invariance
    assert so.stats.statistical_power(0.0, 0.5) == 0.05
    p_pos = so.stats.statistical_power(0.5, 0.2)
    assert p_pos == so.stats.statistical_power(-0.5, 0.2)
    np.testing.assert_allclose(
        so.stats.statistical_power(5e100, 2e100), p_pos, rtol=1e-14, atol=1e-14
    )

    # Validation errors
    for args in (
        (0.5, 0.0, 0.05),
        (0.5, -0.2, 0.05),
        (0.5, 0.2, 0.0),
        (0.5, 0.2, 1.0),
        (float("nan"), 0.2, 0.05),
        (float("inf"), 0.2, 0.05),
    ):
        with pytest.raises(so.StatOxideError):
            so.stats.statistical_power(*args)
