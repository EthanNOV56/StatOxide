"""Independent external-ecosystem oracle tests for `so-reg`, `so-panel`, `so-learners`,
and `so-survival` Python Tier-A surface glue closures.

Validates every newly exposed symbol and option against mature independent references
(`scikit-learn`, `statsmodels`, `scipy`, `lifelines`) across `RowMajor` (C-order) and
`ColMajor` (F-order) layouts plus adversarial boundary cases:
  - `so.reg`: `GlmLink::Power` (`link="power"`, `link_power=...`) on `fit_glm`,
    `fit_glm_formula`, `fit_gee`, and `fit_gam`; `fit_elastic_net_path`;
    `solve_ridge_gram` & `solve_ridge_gram_path`; `fit_ridge(..., non_negative=True)`
    & `fit_ridge_cv(..., non_negative=True)`; `fit_rolling_ols` with `weights`,
    `missing="omit"`, and `min_n_obs`; `compute_sandwich_vcov_from_scores`.
  - `so.panel`: `fit_fe_ols_multi` (including `missing="omit"`) and `prepare_fe_ols` /
    `PreparedFeOls` (`fit_outcome`, `fit_outcomes`, vcov overrides).
  - `so.learners`: `fit_grf_causal_forest_with_nuisance` (built-in Rust specs,
    hyperparameter dicts, and live scikit-learn Python callback nuisance learners).
  - `so.survival`: `kaplan_meier_life_table` (unweighted, weighted, log-log/linear/log CIs).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from lifelines import KaplanMeierFitter
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats
from sklearn.linear_model import ElasticNet, Ridge, enet_path
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.regression.rolling import RollingWLS
from statsmodels.tools.sm_exceptions import DomainWarning

import statoxide as so

pytestmark = pytest.mark.oracle


# ============================================================================
# 1. `so.reg`: GlmLink::Power (`fit_glm`, `fit_glm_formula`, `fit_gee`, `fit_gam`)
# ============================================================================


def test_glm_power_link_vs_statsmodels() -> None:
    """Verify `GlmLink::Power` across `fit_glm`, `fit_glm_formula`, `fit_gee`, and `fit_gam`."""
    rng = np.random.default_rng(202621)
    n = 240
    x1 = rng.uniform(0.5, 2.0, size=n)
    x2 = rng.uniform(0.2, 1.5, size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    power = 0.5
    beta_true = np.array([1.8, 0.7, 0.4])
    eta_true = x @ beta_true
    mu_true = np.power(eta_true, 1.0 / power)
    shape = 18.0
    y = rng.gamma(shape=shape, scale=mu_true / shape)

    # 1. Gamma + Power(0.5) link vs statsmodels GLM (C-order & F-order)
    res_c = so.reg.fit_glm(
        np.ascontiguousarray(x),
        y,
        family="gamma",
        link="power",
        link_power=power,
        compute_ame=True,
    )
    res_f = so.reg.fit_glm(
        np.asfortranarray(x),
        y,
        family="gamma",
        link="power",
        link_power=power,
        compute_ame=False,
    )
    res_inline = so.reg.fit_glm(x, y, family="gamma", link="power(0.5)", compute_ame=False)
    res_implicit = so.reg.fit_glm(
        x, y, family="gamma", link=None, link_power=power, compute_ame=False
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        sm_glm = sm.GLM(
            y,
            x,
            family=sm.families.Gamma(
                link=sm.families.links.Power(power=power),
                check_link=False,
            ),
        ).fit()

    np.testing.assert_allclose(res_c.coefficients, sm_glm.params, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(res_c.std_errors, sm_glm.bse, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_c.mu, sm_glm.mu, rtol=1e-7, atol=1e-7)
    assert math.isclose(res_c.deviance, float(sm_glm.deviance), rel_tol=1e-7)
    np.testing.assert_allclose(res_c.coefficients, res_f.coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        res_c.coefficients, res_inline.coefficients, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        res_c.coefficients, res_implicit.coefficients, rtol=1e-12, atol=1e-12
    )

    # 2. Power(0.0) reduces exactly to Log link
    res_p0 = so.reg.fit_glm(x, y, family="gamma", link="power", link_power=0.0, compute_ame=False)
    sm_log = sm.GLM(y, x, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
    np.testing.assert_allclose(res_p0.coefficients, sm_log.params, rtol=1e-7, atol=1e-7)

    # 3. Formula GLM with power link
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    res_fml = so.reg.fit_glm_formula(
        "y ~ x1 + x2", df, family="gamma", link="power", link_power=power, compute_ame=False
    )
    np.testing.assert_allclose(res_fml.coefficients, sm_glm.params, rtol=1e-7, atol=1e-7)

    # 4. GEE with power link vs statsmodels GEE
    groups = np.repeat(np.arange(40, dtype=np.int64), n // 40)
    res_gee = so.reg.fit_gee(
        x,
        y,
        groups,
        family="gamma",
        link="power",
        link_power=power,
        corr_kind="exchangeable",
        tol=1e-8,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DomainWarning)
        sm_gee = sm.GEE(
            y,
            x,
            groups=groups,
            family=sm.families.Gamma(
                link=sm.families.links.Power(power=power),
                check_link=False,
            ),
            cov_struct=Exchangeable(),
        ).fit(ctol=1e-8)
    np.testing.assert_allclose(res_gee["coefficients"], sm_gee.params, rtol=1e-4, atol=1e-4)

    # 5. GAM with power link
    res_gam = so.reg.fit_gam(
        [x1, x2],
        y,
        family="gamma",
        link="power",
        link_power=power,
        n_basis=8,
        lambdas=[0.5, 0.5],
    )
    assert res_gam["converged"] is True
    assert np.all(np.isfinite(res_gam["fitted"]))
    assert float(np.corrcoef(res_gam["fitted"], mu_true)[0, 1]) > 0.9

    # 6. Validation errors
    with pytest.raises(ValueError, match="link_power"):
        so.reg.fit_glm(x, y, family="gamma", link="power")
    with pytest.raises(ValueError, match="link_power"):
        so.reg.fit_glm(x, y, family="gamma", link="log", link_power=0.5)
    with pytest.raises(so.StatOxideError):
        so.reg.fit_glm(x, y, family="gamma", link="power", link_power=float("nan"))


# ============================================================================
# 2. `so.reg`: Warm-Started `fit_elastic_net_path` vs `sklearn.enet_path`
# ============================================================================


def test_fit_elastic_net_path_vs_sklearn() -> None:
    """Verify `fit_elastic_net_path` vs `sklearn.enet_path` and `ElasticNet` (C/F, weights, NN)."""
    rng = np.random.default_rng(202622)
    n, p = 320, 16
    x_raw = rng.normal(size=(n, p))
    beta_true = np.zeros(p)
    beta_true[:5] = [1.8, -1.2, 0.9, 0.7, -0.6]
    y_raw = 2.5 + x_raw @ beta_true + rng.normal(scale=0.6, size=n)
    lams = np.geomspace(1.0, 0.02, 15)

    # 1. Centered no-intercept path vs `sklearn.enet_path` on BOTH C-order and F-order
    xc_c = np.ascontiguousarray(x_raw - x_raw.mean(axis=0))
    xc_f = np.asfortranarray(xc_c)
    yc = np.ascontiguousarray(y_raw - y_raw.mean())

    path_c = so.reg.fit_elastic_net_path(
        xc_c, yc, lambdas=lams, alpha=0.5, fit_intercept=False, tol=1e-11
    )
    path_f = so.reg.fit_elastic_net_path(
        xc_f, yc, lambdas=lams, alpha=0.5, fit_intercept=False, tol=1e-11
    )
    _, sk_coefs, _ = enet_path(xc_c, yc, l1_ratio=0.5, alphas=lams, tol=1e-11)

    assert path_c["coefficients"].shape == (len(lams), p)
    assert path_c["intercepts"].shape == (len(lams),)
    assert np.all(path_c["converged"])
    np.testing.assert_allclose(path_c["coefficients"].T, sk_coefs, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        path_c["coefficients"], path_f["coefficients"], rtol=1e-11, atol=1e-11
    )

    # 2. Intercept + non-negative + observation weights vs sklearn ElasticNet(positive=True)
    weights = 0.5 + (np.arange(n) % 5) * 0.4
    sub_lams = np.array([0.4, 0.1, 0.02])
    path_nn = so.reg.fit_elastic_net_path(
        x_raw,
        y_raw,
        lambdas=sub_lams,
        alpha=0.6,
        fit_intercept=True,
        non_negative=True,
        weights=weights,
        tol=1e-11,
    )
    assert np.all(path_nn["coefficients"] >= 0.0)
    assert np.all(path_nn["converged"])
    for idx, lv in enumerate(sub_lams):
        sk = ElasticNet(
            alpha=float(lv),
            l1_ratio=0.6,
            fit_intercept=True,
            positive=True,
            tol=1e-12,
            max_iter=20_000,
        ).fit(x_raw, y_raw, sample_weight=weights)
        np.testing.assert_allclose(path_nn["coefficients"][idx], sk.coef_, rtol=1e-6, atol=1e-6)
        assert math.isclose(
            float(path_nn["intercepts"][idx]), float(sk.intercept_), rel_tol=1e-6, abs_tol=1e-6
        )

    # 3. Auto-generated lambda grid (`lambdas=None`) + penalty_factors + error rejection
    auto_path = so.reg.fit_elastic_net_path(
        x_raw, y_raw, lambdas=None, alpha=0.8, n_lambdas=10, tol=1e-10
    )
    assert auto_path["lambdas"].shape == (10,)
    assert np.all(np.diff(auto_path["lambdas"]) <= 0.0)
    assert np.all(auto_path["converged"])
    assert np.max(np.abs(auto_path["coefficients"][0])) <= 1e-9

    pf = np.ones(p)
    pf[0] = 0.0
    pf_path = so.reg.fit_elastic_net_path(
        x_raw, y_raw, lambdas=[0.5, 0.1], alpha=1.0, penalty_factors=pf, tol=1e-10
    )
    assert abs(float(pf_path["coefficients"][0, 0])) > 0.5

    x_nan = x_raw.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.reg.fit_elastic_net_path(x_nan, y_raw, lambdas=sub_lams)


# ============================================================================
# 3. `so.reg`: `solve_ridge_gram`, `solve_ridge_gram_path`, Non-Negative Ridge & CV
# ============================================================================


def test_ridge_gram_and_non_negative_ridge_vs_sklearn() -> None:
    """Verify `solve_ridge_gram*`, `fit_ridge(non_negative=True)`, `fit_ridge_cv(non_negative=True)`."""
    rng = np.random.default_rng(202623)
    n, p = 180, 8
    x = rng.normal(size=(n, p))
    beta_true = np.array([1.5, -1.0, 0.8, -0.4, 0.6, 0.0, -0.3, 0.9])
    y = 3.2 + x @ beta_true + rng.normal(scale=0.5, size=n)

    x_mean = x.mean(axis=0)
    y_mean = float(y.mean())
    xc = x - x_mean
    yc = y - y_mean
    g_c = xc.T @ xc
    c_c = xc.T @ yc

    lams = np.array([0.5, 5.0, 25.0])

    # 1. Unconstrained Gram single & path vs sklearn Ridge (C-order & F-order)
    gp_c = so.reg.solve_ridge_gram_path(
        np.ascontiguousarray(g_c), c_c, n, lams, x_mean=x_mean, y_mean=y_mean, non_negative=False
    )
    gp_f = so.reg.solve_ridge_gram_path(
        np.asfortranarray(g_c), c_c, n, lams, x_mean=x_mean, y_mean=y_mean, non_negative=False
    )
    np.testing.assert_allclose(gp_c["coefficients"], gp_f["coefficients"], rtol=1e-12, atol=1e-12)
    _, s_vals, _ = np.linalg.svd(xc, full_matrices=False)

    for idx, lv in enumerate(lams):
        g_one = so.reg.solve_ridge_gram(
            g_c, c_c, n, float(lv), x_mean=x_mean, y_mean=y_mean, non_negative=False
        )
        sk = Ridge(alpha=float(lv), fit_intercept=True, solver="svd").fit(x, y)
        np.testing.assert_allclose(g_one["coefficients"], sk.coef_, rtol=1e-11, atol=1e-11)
        assert math.isclose(g_one["intercept"], float(sk.intercept_), rel_tol=1e-11, abs_tol=1e-11)
        np.testing.assert_allclose(
            gp_c["coefficients"][idx], g_one["coefficients"], rtol=1e-13, atol=1e-13
        )
        exp_df = 1.0 + float(np.sum((s_vals**2) / (s_vals**2 + float(lv))))
        assert math.isclose(g_one["effective_df"], exp_df, rel_tol=1e-11)
        assert math.isclose(float(gp_c["effective_dfs"][idx]), exp_df, rel_tol=1e-11)

    # 2. Non-negative Gram single/path AND `fit_ridge(..., non_negative=True)` vs sklearn & SciPy
    gp_nn = so.reg.solve_ridge_gram_path(
        g_c, c_c, n, lams, x_mean=x_mean, y_mean=y_mean, non_negative=True
    )
    x_new = rng.normal(size=(10, p))
    for idx, lv in enumerate(lams):
        sk_nn = Ridge(alpha=float(lv), fit_intercept=True, positive=True, tol=1e-12).fit(x, y)
        g_nn = so.reg.solve_ridge_gram(
            g_c, c_c, n, float(lv), x_mean=x_mean, y_mean=y_mean, non_negative=True
        )
        r_nn_c = so.reg.fit_ridge(
            np.ascontiguousarray(x),
            y,
            lam=float(lv),
            fit_intercept=True,
            x_new=x_new,
            non_negative=True,
        )
        r_nn_f = so.reg.fit_ridge(
            np.asfortranarray(x),
            y,
            lam=float(lv),
            fit_intercept=True,
            non_negative=True,
        )
        x_aug = np.vstack([xc, math.sqrt(float(lv)) * np.eye(p)])
        y_aug = np.concatenate([yc, np.zeros(p)])
        nnls_coef, _ = sp_opt.nnls(x_aug, y_aug)
        nnls_intercept = y_mean - float(x_mean @ nnls_coef)
        nnls_pred = x_new @ nnls_coef + nnls_intercept

        assert np.all(g_nn["coefficients"] >= 0.0)
        assert np.all(r_nn_c["coefficients"] >= 0.0)
        np.testing.assert_allclose(g_nn["coefficients"], nnls_coef, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gp_nn["coefficients"][idx], nnls_coef, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r_nn_c["coefficients"], nnls_coef, rtol=1e-12, atol=1e-12)
        assert math.isclose(r_nn_c["intercept"], nnls_intercept, rel_tol=1e-12, abs_tol=1e-12)
        np.testing.assert_allclose(r_nn_c["predicted"], nnls_pred, rtol=1e-12, atol=1e-12)
        # sklearn Ridge(positive=True) solves via L-BFGS-B (~1e-7 accuracy vs exact active-set NNLS).
        np.testing.assert_allclose(g_nn["coefficients"], sk_nn.coef_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gp_nn["coefficients"][idx], sk_nn.coef_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(r_nn_c["coefficients"], sk_nn.coef_, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(r_nn_c["coefficients"], r_nn_f["coefficients"], rtol=1e-11)
        assert math.isclose(
            r_nn_c["intercept"], float(sk_nn.intercept_), rel_tol=1e-6, abs_tol=1e-6
        )
        np.testing.assert_allclose(r_nn_c["predicted"], sk_nn.predict(x_new), rtol=1e-6, atol=1e-6)

    # Independent SciPy L-BFGS-B check for no-intercept non-negative Ridge
    lam0 = 4.0
    r_ni = so.reg.fit_ridge(x, y, lam=lam0, fit_intercept=False, non_negative=True)
    sp_res = sp_opt.minimize(
        lambda b: float(np.sum((y - x @ b) ** 2) + lam0 * np.sum(b**2)),
        np.zeros(p),
        jac=lambda b: 2.0 * (x.T @ (x @ b - y) + lam0 * b),
        bounds=[(0.0, None)] * p,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-13},
    )
    assert sp_res.success
    np.testing.assert_allclose(r_ni["coefficients"], sp_res.x, rtol=1e-7, atol=1e-7)
    assert r_ni["intercept"] == 0.0

    # 3. `fit_ridge_cv(..., non_negative=True)` for both GCV and LOOCV
    grid = np.array([0.1, 1.0, 5.0, 20.0, 100.0])
    for crit in ("gcv", "loocv"):
        cv_nn = so.reg.fit_ridge_cv(
            x, y, lambdas=grid, criterion=crit, fit_intercept=True, non_negative=True
        )
        best_idx = int(np.argmin(cv_nn["scores"]))
        assert math.isclose(cv_nn["best_lambda"], float(grid[best_idx]), rel_tol=1e-15)
        assert np.all(cv_nn["coefficients"] >= 0.0)
        ref_best = so.reg.fit_ridge(
            x, y, lam=cv_nn["best_lambda"], fit_intercept=True, non_negative=True
        )
        np.testing.assert_allclose(
            cv_nn["coefficients"], ref_best["coefficients"], rtol=1e-11, atol=1e-11
        )
        assert math.isclose(cv_nn[crit], ref_best[crit], rel_tol=1e-11)

    # 4. Adversarial: +1e7 shift invariance & indefinite Gram rejection
    r_shift = so.reg.fit_ridge(x + 1e7, y + 5e6, lam=5.0, fit_intercept=True, non_negative=True)
    sk_base = Ridge(alpha=5.0, fit_intercept=True, positive=True, tol=1e-12).fit(x, y)
    np.testing.assert_allclose(r_shift["coefficients"], sk_base.coef_, rtol=1e-5, atol=1e-5)

    g_bad = -np.eye(p)
    with pytest.raises(so.StatOxideError):
        so.reg.solve_ridge_gram(g_bad, c_c, n, 1.0)


# ============================================================================
# 4. `so.reg`: `fit_rolling_ols` with `weights`, `missing="omit"`, `min_n_obs`
# ============================================================================


def test_fit_rolling_ols_with_config_vs_statsmodels() -> None:
    """Verify `fit_rolling_ols` with weights, `missing='omit'`, and `min_n_obs` vs statsmodels."""
    rng = np.random.default_rng(202624)
    t_len, p, window = 120, 3, 25
    x = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, p - 1))])
    beta_true = np.array([1.0, 2.0, -1.5])
    y = x @ beta_true + rng.normal(scale=0.4, size=t_len)
    weights_pos = 0.5 + rng.uniform(0.0, 2.0, size=t_len)
    weights_zero = np.where(np.arange(t_len) % 17 == 0, 0.0, weights_pos)

    # 1. Weighted rolling OLS with strictly positive weights (C-order & F-order) vs RollingWLS
    so_w_c = so.reg.fit_rolling_ols(np.ascontiguousarray(x), y, window=window, weights=weights_pos)
    so_w_f = so.reg.fit_rolling_ols(np.asfortranarray(x), y, window=window, weights=weights_pos)
    sm_w = RollingWLS(y, x, window=window, weights=weights_pos).fit()
    valid = ~np.isnan(sm_w.params[:, 0])

    np.testing.assert_allclose(so_w_c["params"], sm_w.params[valid], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(so_w_c["std_errors"], sm_w.bse[valid], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(so_w_c["r_squared"], sm_w.rsquared[valid], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(so_w_c["params"], so_w_f["params"], rtol=1e-12, atol=1e-12)

    # 2. Zero-weight omission + `missing="omit"` + `min_n_obs` vs window-by-window statsmodels WLS
    x_miss = x.copy()
    y_miss = y.copy()
    # Inject a dense block of NaNs so some windows drop below min_n_obs=18 while others remain valid
    y_miss[40:49] = np.nan
    x_miss[10, 1] = np.nan
    min_obs = 18

    so_omit = so.reg.fit_rolling_ols(
        x_miss, y_miss, window=window, weights=weights_zero, missing="omit", min_n_obs=min_obs
    )
    n_win = t_len - window + 1
    assert so_omit["params"].shape == (n_win, p)

    saw_nan_window = False
    saw_valid_partial_window = False
    for w_idx in range(n_win):
        xw = x_miss[w_idx : w_idx + window]
        yw = y_miss[w_idx : w_idx + window]
        ww = weights_zero[w_idx : w_idx + window]
        mask = np.isfinite(yw) & np.all(np.isfinite(xw), axis=1) & (ww > 0.0)
        n_eff = int(np.sum(mask))
        assert int(so_omit["n_obs"][w_idx]) == n_eff
        if n_eff < min_obs:
            saw_nan_window = True
            assert np.all(np.isnan(so_omit["params"][w_idx]))
        else:
            if n_eff < window:
                saw_valid_partial_window = True
            fit_ref = sm.WLS(yw[mask], xw[mask], weights=ww[mask]).fit()
            np.testing.assert_allclose(
                so_omit["params"][w_idx], fit_ref.params, rtol=1e-10, atol=1e-10
            )
            np.testing.assert_allclose(
                so_omit["std_errors"][w_idx], fit_ref.bse, rtol=1e-10, atol=1e-10
            )
    assert saw_nan_window and saw_valid_partial_window

    # 3. `missing="raise"` rejects NaN; `missing="propagate"` rejected cleanly
    with pytest.raises(so.StatOxideError):
        so.reg.fit_rolling_ols(x_miss, y_miss, window=window, missing="raise")
    with pytest.raises(so.StatOxideError):
        so.reg.fit_rolling_ols(x, y, window=window, missing="propagate")


# ============================================================================
# 5. `so.reg`: `compute_sandwich_vcov_from_scores` vs `statsmodels`
# ============================================================================


def test_compute_sandwich_vcov_from_scores_vs_statsmodels() -> None:
    """Verify `compute_sandwich_vcov_from_scores` across HC0..HC3, HAC, cluster, DK, bootstrap."""
    rng = np.random.default_rng(202625)
    n, p = 150, 4
    x = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    beta_true = np.array([1.2, -0.8, 0.5, 1.1])
    clusters = np.repeat(np.arange(15, dtype=np.int64), n // 15)
    time_ids = np.tile(np.arange(n // 15, dtype=np.int64), 15)
    eps = rng.normal(scale=0.5 + 0.5 * np.abs(x[:, 1]), size=n)
    y = x @ beta_true + eps

    sm_fit = sm.OLS(y, x).fit()
    bread = np.linalg.inv(x.T @ x)
    scores = x * sm_fit.resid[:, None]
    hat_diag = np.diag(x @ bread @ x.T)
    df_resid = float(n - p)

    # Homoskedastic
    v_hom = so.reg.compute_sandwich_vcov_from_scores(
        bread, scores, vcov_kind="homoskedastic", df_resid=df_resid, sigma2=float(sm_fit.mse_resid)
    )
    np.testing.assert_allclose(v_hom, sm_fit.cov_params(), rtol=1e-12, atol=1e-12)

    # HC0, HC1, HC2, HC3 (including C-order vs F-order parity)
    for kind, sm_type in (("hc0", "HC0"), ("hc1", "HC1"), ("hc2", "HC2"), ("hc3", "HC3")):
        v_c = so.reg.compute_sandwich_vcov_from_scores(
            np.ascontiguousarray(bread),
            np.ascontiguousarray(scores),
            vcov_kind=kind,
            df_resid=df_resid,
            hat_diag=hat_diag,
        )
        v_f = so.reg.compute_sandwich_vcov_from_scores(
            np.asfortranarray(bread),
            np.asfortranarray(scores),
            vcov_kind=kind,
            df_resid=df_resid,
            hat_diag=hat_diag,
        )
        v_sm = sm_fit.get_robustcov_results(cov_type=sm_type).cov_params()
        np.testing.assert_allclose(v_c, v_sm, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(v_c, v_f, rtol=1e-13, atol=1e-13)

    # HAC (Newey-West Bartlett, lags=3)
    v_hac = so.reg.compute_sandwich_vcov_from_scores(
        bread, scores, vcov_kind="hac", hac_lags=3, hac_kernel="bartlett"
    )
    v_sm_hac = sm_fit.get_robustcov_results(cov_type="HAC", maxlags=3).cov_params()
    np.testing.assert_allclose(v_hac, v_sm_hac, rtol=1e-11, atol=1e-11)

    # One-way cluster-robust with small-sample correction
    v_cl = so.reg.compute_sandwich_vcov_from_scores(
        bread,
        scores,
        vcov_kind="clustered",
        df_resid=df_resid,
        clusters=clusters,
        small_sample_correction=True,
    )
    v_sm_cl = sm_fit.get_robustcov_results(
        cov_type="cluster", groups=clusters, use_correction=True
    ).cov_params()
    np.testing.assert_allclose(v_cl, v_sm_cl, rtol=1e-11, atol=1e-11)

    # Driscoll-Kraay & deterministic bootstrap
    v_dk = so.reg.compute_sandwich_vcov_from_scores(
        bread, scores, vcov_kind="driscoll_kraay", time_ids=time_ids, hac_lags=2
    )
    assert v_dk.shape == (p, p)
    np.testing.assert_allclose(v_dk, v_dk.T, atol=1e-14)
    assert np.all(np.diag(v_dk) > 0.0)

    v_b1 = so.reg.compute_sandwich_vcov_from_scores(
        bread, scores, vcov_kind="bootstrap", n_boot=100, seed=123
    )
    v_b2 = so.reg.compute_sandwich_vcov_from_scores(
        bread, scores, vcov_kind="bootstrap", n_boot=100, seed=123
    )
    np.testing.assert_allclose(v_b1, v_b2, rtol=0.0, atol=0.0)

    # Error handling: NaN scores rejected
    bad_scores = scores.copy()
    bad_scores[1, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.reg.compute_sandwich_vcov_from_scores(bread, bad_scores, vcov_kind="hc0")


# ============================================================================
# 6. `so.panel`: `fit_fe_ols_multi`, `prepare_fe_ols`, `PreparedFeOls::fit_outcome`
# ============================================================================


def _lsdv_fit(
    y: np.ndarray,
    x: np.ndarray,
    firm: np.ndarray,
    year: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent LSDV reference via statsmodels OLS on explicit FE dummies."""
    f_vals = np.unique(firm)
    t_vals = np.unique(year)
    d_firm = (firm[:, None] == f_vals[None, :]).astype(np.float64)
    d_year = (year[:, None] == t_vals[None, 1:]).astype(np.float64)
    design = np.column_stack([x, d_firm, d_year])
    res = sm.OLS(y, design).fit()
    p = x.shape[1]
    return np.asarray(res.params[:p], dtype=np.float64), np.asarray(res.bse[:p], dtype=np.float64)


def test_panel_fe_ols_multi_and_prepared_vs_lsdv() -> None:
    """Verify `fit_fe_ols_multi` and `prepare_fe_ols` / `PreparedFeOls` vs independent LSDV."""
    rng = np.random.default_rng(202626)
    n_firms, n_years, p = 20, 8, 3
    firm_base = np.repeat(np.arange(n_firms, dtype=np.int64), n_years)
    year_base = np.tile(np.arange(n_years, dtype=np.int64), n_firms)
    # Add 2 singleton rows (unique firm IDs) to verify Correia singleton pruning
    firm = np.concatenate([firm_base, np.array([n_firms, n_firms + 1], dtype=np.int64)])
    year = np.concatenate([year_base, np.array([0, 1], dtype=np.int64)])
    n = len(firm)

    x = rng.normal(size=(n, p))
    fe_f = rng.normal(scale=1.5, size=n_firms + 2)
    fe_t = rng.normal(scale=1.0, size=n_years)
    betas = np.array([[1.5, -0.8, 0.6], [-0.4, 2.1, 0.3], [0.9, 0.5, -1.3]])
    ys_mat = np.column_stack(
        [fe_f[firm] + fe_t[year] + x @ betas[k] + rng.normal(scale=0.4, size=n) for k in range(3)]
    )

    # 1. `fit_fe_ols_multi` on C-order 2D, F-order 2D, and list of 1D arrays vs LSDV
    multi_c = so.panel.fit_fe_ols_multi(
        np.ascontiguousarray(ys_mat),
        np.ascontiguousarray(x),
        fe_groups=[firm, year],
        vcov="homoskedastic",
    )
    multi_f = so.panel.fit_fe_ols_multi(
        np.asfortranarray(ys_mat),
        np.asfortranarray(x),
        fe_groups=[firm, year],
        vcov="homoskedastic",
    )
    multi_list = so.panel.fit_fe_ols_multi(
        [ys_mat[:, 0], ys_mat[:, 1], ys_mat[:, 2]],
        x,
        fe_groups=[firm, year],
        vcov="homoskedastic",
    )

    assert len(multi_c) == 3
    active_non_sing = np.arange(n_firms * n_years)
    for k in range(3):
        lsdv_b, lsdv_se = _lsdv_fit(
            ys_mat[active_non_sing, k],
            x[active_non_sing],
            firm[active_non_sing],
            year[active_non_sing],
        )
        np.testing.assert_allclose(multi_c[k].coefficients, lsdv_b, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(multi_c[k].std_errors, lsdv_se, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            multi_c[k].coefficients, multi_f[k].coefficients, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            multi_c[k].coefficients, multi_list[k].coefficients, rtol=1e-12, atol=1e-12
        )
        assert multi_c[k].n_singletons_dropped == 2

    # 2. `fit_fe_ols_multi` with `missing="omit"` enforces joint common sample across outcomes
    ys_miss = ys_mat.copy()
    ys_miss[5, 0] = np.nan
    ys_miss[22, 2] = np.nan
    multi_omit = so.panel.fit_fe_ols_multi(
        ys_miss, x, fe_groups=[firm, year], vcov="homoskedastic", missing="omit"
    )
    keep = np.array([i for i in active_non_sing if i not in (5, 22)], dtype=np.int64)
    for k in range(3):
        lsdv_b, lsdv_se = _lsdv_fit(ys_miss[keep, k], x[keep], firm[keep], year[keep])
        np.testing.assert_allclose(multi_omit[k].coefficients, lsdv_b, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(multi_omit[k].std_errors, lsdv_se, rtol=1e-9, atol=1e-9)
        assert multi_omit[k].n_obs_input == n

    # 3. `prepare_fe_ols` + `PreparedFeOls` (`fit_outcome`, `fit_outcomes`, vcov overrides)
    prep = so.panel.prepare_fe_ols(
        x, fe_groups=[firm, year], vcov="homoskedastic", col_names=["x0", "x1", "x2"]
    )
    assert isinstance(prep, so.panel.PreparedFeOls)
    assert prep.n_obs_input == n
    assert prep.n_obs == n_firms * n_years
    assert prep.n_features == p
    assert prep.n_singletons_dropped == 2
    assert prep.rank == p
    assert prep.absorbed_dof == n_firms + n_years - 1
    assert prep.connected_components == 1
    assert math.isclose(prep.hdfe_tol, 1e-10)
    assert prep.active_mask.shape == (n,)
    assert int(np.sum(prep.active_mask)) == n_firms * n_years

    # Reuse prepared handle for default vcov, HC1 override, and clustered override
    fit0 = prep.fit_outcome(ys_mat[:, 0])
    assert isinstance(fit0, so.panel.FeOlsResult)
    np.testing.assert_allclose(fit0.coefficients, multi_c[0].coefficients, rtol=1e-13)
    np.testing.assert_allclose(fit0.std_errors, multi_c[0].std_errors, rtol=1e-13)

    fit0_hc1 = prep.fit_outcome(ys_mat[:, 0], vcov="hc1")
    ref_hc1 = so.panel.fit_fe_ols(ys_mat[:, 0], x, fe_groups=[firm, year], vcov="hc1")
    np.testing.assert_allclose(fit0_hc1.std_errors, ref_hc1.std_errors, rtol=1e-12)

    fit0_cl = prep.fit_outcome(ys_mat[:, 0], vcov="clustered", clusters=firm)
    ref_cl = so.panel.fit_fe_ols(
        ys_mat[:, 0], x, fe_groups=[firm, year], vcov="clustered", clusters=firm
    )
    np.testing.assert_allclose(fit0_cl.std_errors, ref_cl.std_errors, rtol=1e-12)

    batch = prep.fit_outcomes(ys_mat)
    assert len(batch) == 3
    for k in range(3):
        assert isinstance(batch[k], so.panel.FeOlsResult)
        np.testing.assert_allclose(batch[k].coefficients, multi_c[k].coefficients, rtol=1e-13)

    # Precondition P1: NaN outcome rejected on PreparedFeOls::fit_outcome
    with pytest.raises(so.StatOxideError):
        prep.fit_outcome(ys_miss[:, 0])


# ============================================================================
# 7. `so.learners`: `fit_grf_causal_forest_with_nuisance` (Rust + sklearn callbacks)
# ============================================================================


def test_grf_causal_forest_with_nuisance_rust_and_sklearn() -> None:
    """Verify `fit_grf_causal_forest_with_nuisance` with Rust specs, dicts, & sklearn callbacks."""
    rng = np.random.default_rng(202627)
    n, p = 360, 4
    x = rng.normal(size=(n, p))
    propensity = sp_special.expit(0.6 * x[:, 1])
    w = rng.binomial(1, propensity).astype(np.float64)
    m_true = 1.0 + 1.2 * x[:, 0] - 0.8 * x[:, 1]
    tau_true = np.where(x[:, 0] > 0.0, 3.5, 1.5)
    y = m_true + tau_true * w + rng.normal(scale=0.5, size=n)

    x_hi = np.tile(np.array([[1.2, 0.0, 0.0, 0.0]]), (6, 1))
    x_lo = np.tile(np.array([[-1.2, 0.0, 0.0, 0.0]]), (6, 1))

    # 1. Pure-Rust string spec (`ridge`) on C-order and F-order (seed deterministic)
    cf_c = so.learners.fit_grf_causal_forest_with_nuisance(
        np.ascontiguousarray(x),
        y,
        w,
        y_learner="ridge",
        w_learner="ridge",
        n_folds=5,
        n_trees=100,
        num_groups=20,
        seed=42,
    )
    cf_f = so.learners.fit_grf_causal_forest_with_nuisance(
        np.asfortranarray(x),
        y,
        w,
        y_learner="ridge",
        w_learner="ridge",
        n_folds=5,
        n_trees=100,
        num_groups=20,
        seed=42,
    )
    assert isinstance(cf_c, so.learners.GrfCausalForest)
    assert cf_c.y_hat is not None and cf_c.w_hat is not None
    assert cf_c.y_hat.shape == (n,) and cf_c.w_hat.shape == (n,)
    assert abs(cf_c.global_ate - 2.5) < 0.45
    assert float(np.corrcoef(cf_c.w_hat, propensity)[0, 1]) > 0.7

    pred_hi = cf_c.predict(x_hi, alpha=0.05)
    pred_lo = cf_c.predict(x_lo, alpha=0.05)
    assert float(np.mean(pred_hi["predictions"])) > float(np.mean(pred_lo["predictions"])) + 0.8
    assert np.all(pred_hi["std_errors"] > 0.0)
    np.testing.assert_allclose(
        cf_c.predict_point(x_hi), cf_f.predict_point(x_hi), rtol=1e-12, atol=1e-12
    )

    # 2. Hyperparameter config dict learner specs
    cf_dict = so.learners.fit_grf_causal_forest_with_nuisance(
        x,
        y,
        w,
        y_learner={"kind": "ridge", "lam": 2.0},
        w_learner={"kind": "ridge", "lam": 2.0},
        n_folds=4,
        n_trees=80,
        num_groups=20,
        seed=42,
    )
    assert abs(cf_dict.global_ate - 2.5) < 0.45

    # 3. Live external `sklearn.linear_model.Ridge` Python callbacks as custom nuisance learners
    sk_y = Ridge(alpha=2.0)
    sk_w = Ridge(alpha=2.0)
    cf_sk = so.learners.fit_grf_causal_forest_with_nuisance(
        x,
        y,
        w,
        y_learner=sk_y,
        w_learner=sk_w,
        n_folds=4,
        n_trees=80,
        num_groups=20,
        seed=42,
    )
    assert cf_sk.y_hat is not None and cf_sk.w_hat is not None
    # Ridge(alpha=2.0) in sklearn and StatOxide Ridge(lam=2.0) produce identical nuisance fits
    np.testing.assert_allclose(cf_sk.y_hat, cf_dict.y_hat, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(cf_sk.w_hat, cf_dict.w_hat, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        cf_sk.predict_point(x_hi), cf_dict.predict_point(x_hi), rtol=1e-9, atol=1e-9
    )

    # 4. Validation errors
    with pytest.raises(ValueError, match="n_folds"):
        so.learners.fit_grf_causal_forest_with_nuisance(x, y, w, n_folds=1)
    x_nan = x.copy()
    x_nan[0, 0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.learners.fit_grf_causal_forest_with_nuisance(x_nan, y, w, y_learner="ridge")


# ============================================================================
# 8. `so.survival`: `kaplan_meier_life_table` vs `lifelines.KaplanMeierFitter`
# ============================================================================


def test_kaplan_meier_life_table_vs_lifelines() -> None:
    """Verify `kaplan_meier_life_table` against `lifelines.KaplanMeierFitter` & Greenwood formula."""
    times = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 8.0, 10.0, 10.0, 12.0])
    events = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0], dtype=bool)

    rows = so.survival.kaplan_meier_life_table(times, events, alpha=0.05, ci_method="loglog")
    km = so.survival.kaplan_meier(times, events, alpha=0.05, ci_method="loglog")

    kmf = KaplanMeierFitter(alpha=0.05).fit(times, event_observed=events)
    et = kmf.event_table
    sf = kmf.survival_function_["KM_estimate"]
    ci = kmf.confidence_interval_

    assert len(rows) == len(km["timeline"])
    z = float(sp_stats.norm.ppf(0.975))
    greenwood_sum = 0.0
    s_curr = 1.0

    for j, row in enumerate(rows):
        t = row["time"]
        assert math.isclose(t, float(km["timeline"][j]), rel_tol=1e-15)
        assert math.isclose(row["n_at_risk"], float(et.loc[t, "at_risk"]), rel_tol=1e-12)
        assert math.isclose(row["n_events"], float(et.loc[t, "observed"]), rel_tol=1e-12)
        assert math.isclose(row["n_censored"], float(et.loc[t, "censored"]), rel_tol=1e-12)
        assert math.isclose(row["survival"], float(sf.loc[t]), rel_tol=1e-12)
        assert math.isclose(row["ci_lower"], float(ci.loc[t].iloc[0]), rel_tol=1e-10, abs_tol=1e-10)
        assert math.isclose(row["ci_upper"], float(ci.loc[t].iloc[1]), rel_tol=1e-10, abs_tol=1e-10)

        # Independent Greenwood standard error check
        nj = row["n_at_risk"]
        dj = row["n_events"]
        if dj > 0.0 and nj > dj:
            s_curr *= 1.0 - dj / nj
            greenwood_sum += dj / (nj * (nj - dj))
        exp_se = s_curr * math.sqrt(greenwood_sum)
        assert math.isclose(row["std_error"], exp_se, rel_tol=1e-12, abs_tol=1e-12)

    # Linear CI and weighted life table check
    weights = np.array([1.5, 2.0, 1.0, 1.5, 0.5, 2.0, 1.0, 1.5, 1.0, 2.5, 1.0, 1.0])
    rows_lin = so.survival.kaplan_meier_life_table(
        times, events, weights=weights, alpha=0.05, ci_method="linear"
    )
    kmf_w = KaplanMeierFitter(alpha=0.05).fit(times, event_observed=events, weights=weights)
    for row in rows_lin:
        t = row["time"]
        assert math.isclose(
            row["survival"], float(kmf_w.survival_function_["KM_estimate"].loc[t]), rel_tol=1e-11
        )
        exp_lo = max(0.0, min(1.0, row["survival"] - z * row["std_error"]))
        exp_hi = max(0.0, min(1.0, row["survival"] + z * row["std_error"]))
        assert math.isclose(row["ci_lower"], exp_lo, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(row["ci_upper"], exp_hi, rel_tol=1e-12, abs_tol=1e-12)

    # NaN rejection
    bad_times = times.copy()
    bad_times[0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.survival.kaplan_meier_life_table(bad_times, events)
