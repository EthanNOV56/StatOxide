"""Live statsmodels oracle suite for HAC finite-sample `n / df_resid` correction (GH #17d).

Verifies both `small_sample_correction=False` (and omitted default `None`) and
`small_sample_correction=True` across OLS, formula OLS, WLS, GLM, and standalone
sandwich covariance entry points against `statsmodels` (`cov_type='HAC'`,
`cov_kwds={'maxlags': L, 'use_correction': ...}`) and textbook Parzen / Quadratic
Spectral kernel formulas, plus negative `df_resid <= 0` guards.
"""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
import statsmodels.stats.sandwich_covariance as sm_sw

import statoxide as so

pytestmark = pytest.mark.oracle


def _make_ar1_ols_data(n: int = 80, seed: int = 202617) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = 0.35 * np.sin(np.arange(n, dtype=float) * 0.25) + rng.standard_normal(n)
    x = np.column_stack([np.ones(n), x1, x2])
    eps = np.empty(n, dtype=float)
    prev = 0.0
    for t in range(n):
        prev = 0.6 * prev + float(rng.standard_normal())
        eps[t] = prev
    y = x @ np.array([1.5, -0.8, 2.25]) + eps
    return x, y


def _parzen_weights(nlags: int) -> np.ndarray:
    """Independent textbook Parzen lag weights for lags 0..=nlags (bw = nlags + 1)."""
    u = np.arange(nlags + 1, dtype=float) / float(nlags + 1)
    w = np.empty_like(u)
    lo = u <= 0.5
    w[lo] = 1.0 - 6.0 * u[lo] ** 2 + 6.0 * u[lo] ** 3
    w[~lo] = 2.0 * (1.0 - u[~lo]) ** 3
    return w


def _qs_kernel_weight(u: float) -> float:
    """Independent textbook Andrews (1991) Quadratic Spectral kernel weight."""
    if u == 0.0:
        return 1.0
    z = 6.0 * np.pi * u / 5.0
    return float((25.0 / (12.0 * np.pi**2 * u**2)) * (np.sin(z) / z - np.cos(z)))


def _textbook_qs_hac_vcov(
    x: np.ndarray, resid: np.ndarray, lags: int, use_correction: bool
) -> np.ndarray:
    """Independent unpruned textbook Quadratic Spectral HAC sandwich (full lags 1..n-1)."""
    n, p = x.shape
    scores = x * resid[:, None]
    bread = np.linalg.inv(x.T @ x)
    meat = scores.T @ scores
    if lags > 0:
        bw = float(min(lags, n - 1))
        for lag in range(1, n):
            w = _qs_kernel_weight(float(lag) / bw)
            gamma = scores[lag:].T @ scores[:-lag]
            meat = meat + w * (gamma + gamma.T)
    vcov = bread @ meat @ bread
    if use_correction:
        vcov = vcov * (float(n) / float(n - p))
    return vcov


@pytest.mark.parametrize("lags", [0, 1, 4, 8])
@pytest.mark.parametrize("use_correction", [False, True])
def test_ols_hac_ssc_matches_statsmodels_bartlett(lags: int, use_correction: bool) -> None:
    x, y = _make_ar1_ols_data(n=80, seed=202617)
    sm_fit = sm.OLS(y, x).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": lags, "use_correction": use_correction},
        use_t=True,
    )
    so_fit = so.reg.fit_ols(
        x,
        y,
        vcov_kind="hac",
        hac_lags=lags,
        hac_kernel="bartlett",
        small_sample_correction=use_correction,
    )

    np.testing.assert_allclose(so_fit["vcov"], sm_fit.cov_params(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(so_fit["std_errors"], sm_fit.bse, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(so_fit["t_values"], sm_fit.tvalues, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(so_fit["p_values"], sm_fit.pvalues, rtol=1e-11, atol=1e-11)

    if not use_correction:
        # Omitted `small_sample_correction` (default None) matches `use_correction=False`.
        so_default = so.reg.fit_ols(x, y, vcov_kind="hac", hac_lags=lags, hac_kernel="bartlett")
        np.testing.assert_allclose(so_default["vcov"], sm_fit.cov_params(), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("use_correction", [False, True])
def test_hac_ssc_parzen_and_quadratic_spectral_oracles(use_correction: bool) -> None:
    x, y = _make_ar1_ols_data(n=72, seed=202618)
    n, p = x.shape
    lags = 4
    sm_base = sm.OLS(y, x).fit()

    # 1. Parzen kernel via statsmodels cov_hac_simple with independent textbook Parzen weights.
    sm_parzen = sm_sw.cov_hac_simple(
        sm_base, nlags=lags, weights_func=_parzen_weights, use_correction=use_correction
    )
    so_parzen = so.reg.fit_ols(
        x,
        y,
        vcov_kind="hac",
        hac_lags=lags,
        hac_kernel="parzen",
        small_sample_correction=use_correction,
    )
    np.testing.assert_allclose(so_parzen["vcov"], sm_parzen, rtol=1e-11, atol=1e-11)

    # 2. Quadratic Spectral kernel via independent unpruned full-series textbook formula.
    ref_qs = _textbook_qs_hac_vcov(x, sm_base.resid, lags=lags, use_correction=use_correction)
    so_qs = so.reg.fit_ols(
        x,
        y,
        vcov_kind="hac",
        hac_lags=lags,
        hac_kernel="quadratic_spectral",
        small_sample_correction=use_correction,
    )
    np.testing.assert_allclose(so_qs["vcov"], ref_qs, rtol=1e-11, atol=1e-11)

    # 3. Auto Andrews bandwidth (`hac_lags=None`) exact `n / df_resid` scaling check.
    if use_correction:
        for kernel in ("bartlett", "parzen", "quadratic_spectral"):
            v_off = so.reg.fit_ols(
                x,
                y,
                vcov_kind="hac",
                hac_lags=None,
                hac_kernel=kernel,
                small_sample_correction=False,
            )["vcov"]
            v_on = so.reg.fit_ols(
                x,
                y,
                vcov_kind="hac",
                hac_lags=None,
                hac_kernel=kernel,
                small_sample_correction=True,
            )["vcov"]
            np.testing.assert_allclose(v_on, v_off * (n / (n - p)), rtol=1e-12, atol=1e-12)


def test_hac_ssc_across_formula_wls_glm_and_sandwich_entrypoints() -> None:
    x, y = _make_ar1_ols_data(n=60, seed=202619)
    lags = 3
    sm_adj = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    sm_raw = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})

    # Formula OLS
    data = {"y": y, "x1": x[:, 1], "x2": x[:, 2]}
    f_adj = so.reg.fit_ols_formula(
        "y ~ x1 + x2", data, vcov_kind="hac", hac_lags=lags, small_sample_correction=True
    )
    f_raw = so.reg.fit_ols_formula(
        "y ~ x1 + x2", data, vcov_kind="hac", hac_lags=lags, small_sample_correction=False
    )
    np.testing.assert_allclose(f_adj["vcov"], sm_adj.cov_params(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(f_raw["vcov"], sm_raw.cov_params(), rtol=1e-11, atol=1e-11)

    # WLS (unit weights == OLS)
    w = np.ones_like(y)
    w_adj = so.reg.fit_wls(x, y, w, vcov_kind="hac", hac_lags=lags, small_sample_correction=True)
    np.testing.assert_allclose(w_adj["vcov"], sm_adj.cov_params(), rtol=1e-11, atol=1e-11)

    # GLM Gaussian identity
    g_adj = so.reg.fit_glm(
        x,
        y,
        family="gaussian",
        link="identity",
        vcov_kind="hac",
        hac_lags=lags,
        small_sample_correction=True,
        compute_ame=False,
    )
    np.testing.assert_allclose(g_adj["vcov"], sm_adj.cov_params(), rtol=1e-11, atol=1e-11)

    # Standalone sandwich entry points
    resid = sm_adj.resid
    sw_adj = so.reg.compute_sandwich_vcov(
        x, resid, vcov_kind="hac", hac_lags=lags, small_sample_correction=True
    )
    sw_raw = so.reg.compute_sandwich_vcov(
        x, resid, vcov_kind="hac", hac_lags=lags, small_sample_correction=False
    )
    np.testing.assert_allclose(sw_adj, sm_adj.cov_params(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(sw_raw, sm_raw.cov_params(), rtol=1e-11, atol=1e-11)

    bread = np.linalg.inv(x.T @ x)
    scores = x * resid[:, None]
    sws_adj = so.reg.compute_sandwich_vcov_from_scores(
        bread,
        scores,
        vcov_kind="hac",
        hac_lags=lags,
        small_sample_correction=True,
    )
    np.testing.assert_allclose(sws_adj, sm_adj.cov_params(), rtol=1e-11, atol=1e-11)

    # Backwards-compat: clustered default (`small_sample_correction=None`) remains `True`.
    clusters = np.repeat(np.arange(12), 5)
    cl_def = so.reg.fit_ols(x, y, vcov_kind="clustered", clusters=clusters)
    cl_true = so.reg.fit_ols(
        x, y, vcov_kind="clustered", clusters=clusters, small_sample_correction=True
    )
    sm_cl = sm.OLS(y, x).fit(
        cov_type="cluster", cov_kwds={"groups": clusters, "use_correction": True}
    )
    np.testing.assert_allclose(cl_def["vcov"], cl_true["vcov"], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(cl_def["vcov"], sm_cl.cov_params(), rtol=1e-11, atol=1e-11)


def test_hac_ssc_rejects_zero_or_invalid_df_resid() -> None:
    x_full, y_full = _make_ar1_ols_data(n=20, seed=202620)
    p = x_full.shape[1]
    x_sat = x_full[:p, :]
    resid_sat = np.full(p, 0.25, dtype=float)

    # Saturated design (`n == p`, `df_resid == 0`) must raise StatOxideError when SSC is enabled.
    with pytest.raises(so.StatOxideError, match="df_resid"):
        so.reg.compute_sandwich_vcov(
            x_sat,
            resid_sat,
            vcov_kind="hac",
            hac_lags=1,
            small_sample_correction=True,
        )

    ok_sat = so.reg.compute_sandwich_vcov(
        x_sat,
        resid_sat,
        vcov_kind="hac",
        hac_lags=1,
        small_sample_correction=False,
    )
    assert ok_sat.shape == (p, p)
    assert np.all(np.isfinite(ok_sat))

    bread = np.linalg.inv(x_full.T @ x_full)
    scores = x_full * (y_full - x_full @ np.linalg.lstsq(x_full, y_full, rcond=None)[0])[:, None]
    for bad_df in (0.0, -3.0, float("nan"), float("inf")):
        with pytest.raises(so.StatOxideError, match="df_resid"):
            so.reg.compute_sandwich_vcov_from_scores(
                bread,
                scores,
                vcov_kind="hac",
                df_resid=bad_df,
                hac_lags=2,
                small_sample_correction=True,
            )

    # Unadjusted HAC with `df_resid=0.0` succeeds cleanly.
    ok = so.reg.compute_sandwich_vcov_from_scores(
        bread,
        scores,
        vcov_kind="hac",
        df_resid=0.0,
        hac_lags=2,
        small_sample_correction=False,
    )
    assert ok.shape == (p, p)
    assert np.all(np.isfinite(ok))
