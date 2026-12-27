"""Live external ecosystem & analytical oracles for `statoxide.post` (Wave A2b-2 / ADR-006).

Verifies all 10 exported symbols of `statoxide.post` (`PostResult`, `HypothesisResult`,
`predictions`, `avg_predictions`, `comparisons`, `avg_comparisons`, `slopes`, `avg_slopes`,
`hypotheses`, `datagrid`) against live `statsmodels`, `scipy.stats`, `pandas`, and exact
independent analytical references across OLS, GLM (Logit/Probit/Poisson/Gamma), FE-OLS,
IV (2SLS), Cox PH, and AFT (Weibull) models, plus ADR-005 weights, missingness policies,
PyBool/np.bool_ guards, and all ADR-006 §3 negative/refusal contracts.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import scipy.stats as sp_stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

import statoxide as so

pytestmark = pytest.mark.oracle


def _adr006_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": np.arange(1, 13, dtype=np.int64),
            "cluster": np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int64),
            "treat": np.array(
                [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
                dtype=np.float64,
            ),
            "x": np.array(
                [1.0, 1.5, 2.0, 2.5, 1.2, 2.2, 3.0, 1.8, 2.8, 3.5, 1.4, 2.4],
                dtype=np.float64,
            ),
            "y_lin": np.array(
                [2.1, 4.3, 3.8, 7.2, 2.5, 6.1, 5.9, 5.0, 5.4, 9.8, 4.1, 4.7],
                dtype=np.float64,
            ),
            "y_bin": np.array(
                [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                dtype=np.float64,
            ),
        }
    )


def _central_fd_grad(fn, theta: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Independent central finite-difference gradient over parameter vector theta."""
    p = len(theta)
    grad = np.zeros(p, dtype=np.float64)
    for j in range(p):
        step = eps * max(1.0, abs(theta[j]))
        tp = theta.copy()
        tm = theta.copy()
        tp[j] += step
        tm[j] -= step
        grad[j] = (fn(tp) - fn(tm)) / (2.0 * step)
    return grad


def test_adr006_ols_and_logit_reference_oracles() -> None:
    """Cross-verify ADR-006 OLS + Binomial Logit fixture live against statsmodels & scipy."""
    df = _adr006_df()
    data = {k: df[k].to_numpy() for k in df.columns}

    # 1. OLS (y_lin ~ treat * x + I(x^2), HC0)
    so_ols = so.reg.fit_ols_formula("y_lin ~ treat * x + I(x^2)", data, vcov_kind="hc0")
    sm_ols = smf.ols("y_lin ~ treat * x + I(x**2)", data=df).fit(cov_type="HC0")
    sm_ols_aligned = np.array(
        [
            sm_ols.params["Intercept"],
            sm_ols.params["treat"],
            sm_ols.params["x"],
            sm_ols.params["I(x ** 2)"],
            sm_ols.params["treat:x"],
        ]
    )
    assert np.allclose(so_ols.coefficients, sm_ols_aligned, rtol=1e-11, atol=1e-12)

    # Unit predictions vs statsmodels get_prediction()
    so_pred = so.post.predictions(so_ols, data)
    assert isinstance(so_pred, so.post.PostResult)
    sm_pred = sm_ols.get_prediction(df)
    assert np.allclose(so_pred.estimates, sm_pred.predicted_mean, rtol=1e-11, atol=1e-12)
    assert np.allclose(so_pred.std_errors, sm_pred.se_mean, rtol=1e-11, atol=1e-12)

    # avg_slopes("x", "dydx") & avg_comparisons("treat", (0, 1), "difference")
    slp_x = so.post.avg_slopes(so_ols, data, "x", kind="dydx")
    assert math.isclose(slp_x.estimates[0], 2.298791471687860, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(slp_x.std_errors[0], 0.028037199540300, rel_tol=1e-12, abs_tol=1e-12)

    cmp_t = so.post.avg_comparisons(
        so_ols, data, "treat", shift=(0.0, 1.0), contrast="difference"
    )
    assert math.isclose(cmp_t.estimates[0], 1.829727623385494, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(cmp_t.std_errors[0], 0.044071581394128, rel_tol=1e-12, abs_tol=1e-12)

    # Student-t inference vs scipy.stats.t & statsmodels t_test
    h_t = so.post.hypotheses(so_ols, "treat + 2 * treat:x = 0", dist="student_t")
    assert isinstance(h_t, so.post.HypothesisResult)
    sm_tt = sm_ols.t_test("treat + 2 * treat:x = 0")
    assert math.isclose(h_t.estimates[0], float(np.asarray(sm_tt.effect).ravel()[0]), rel_tol=1e-11)
    assert math.isclose(h_t.std_errors[0], float(np.asarray(sm_tt.sd).ravel()[0]), rel_tol=1e-11)
    expected_t_p = float(2.0 * sp_stats.t.sf(abs(h_t.statistics[0]), df=so_ols.df_resid))
    assert math.isclose(h_t.p_values[0], expected_t_p, rel_tol=1e-11)
    assert h_t.joint["is_f_test"] is True

    # 2. Binomial Logit GLM (y_bin ~ treat * x, Fisher VCOV)
    so_glm = so.reg.fit_glm_formula(
        "y_bin ~ treat * x",
        data,
        family="binomial",
        link="logit",
    )
    sm_glm = smf.glm("y_bin ~ treat * x", data=df, family=sm.families.Binomial()).fit(
        tol=1e-14, maxiter=200
    )
    theta = sm_glm.params.to_numpy()
    vcov_sm = sm_glm.cov_params().to_numpy()
    assert np.allclose(so_glm.coefficients, theta, rtol=1e-8, atol=1e-9)
    assert np.allclose(so_glm.vcov(), vcov_sm, rtol=1e-7, atol=1e-8)

    ap = so.post.avg_predictions(so_glm, data)
    assert math.isclose(ap.estimates[0], 0.583333333333333, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ap.std_errors[0], 0.124820135736792, rel_tol=1e-7, abs_tol=1e-8)

    ac_diff = so.post.avg_comparisons(
        so_glm, data, "treat", shift=(0.0, 1.0), contrast="difference"
    )
    assert math.isclose(ac_diff.estimates[0], 0.156157702654830, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ac_diff.std_errors[0], 0.251178600140469, rel_tol=1e-7, abs_tol=1e-8)

    ac_ravg = so.post.avg_comparisons(
        so_glm, data, "treat", shift=(0.0, 1.0), contrast="ratio_avg"
    )
    assert math.isclose(ac_ravg.estimates[0], 1.311441208467493, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ac_ravg.std_errors[0], 0.586880577653774, rel_tol=1e-7, abs_tol=1e-7)

    as_x = so.post.avg_slopes(so_glm, data, "x", kind="dydx")
    assert math.isclose(as_x.estimates[0], 0.282096909238735, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(as_x.std_errors[0], 0.149336010838875, rel_tol=1e-7, abs_tol=1e-7)

    as_by = so.post.avg_slopes(so_glm, data, "x", kind="dydx", by="treat")
    assert len(as_by) == 2
    assert math.isclose(as_by.estimates[0], 0.300954243555841, rel_tol=1e-9)
    assert math.isclose(as_by.estimates[1], 0.263239574921629, rel_tol=1e-9)

    as_eyex = so.post.avg_slopes(so_glm, data, "x", kind="eyex")
    assert math.isclose(as_eyex.estimates[0], 1.104668804576920, rel_tol=1e-9)
    assert math.isclose(as_eyex.std_errors[0], 0.774365001647054, rel_tol=1e-7)

    # datagrid(mean_or_mode) + predictions + hypotheses(PostResult)
    grid = so.post.datagrid(data, {"treat": [0.0, 1.0]}, model=so_glm)
    gp = so.post.predictions(so_glm, grid)
    assert len(gp) == 2
    assert math.isclose(gp.estimates[0], 0.507743934973756, rel_tol=1e-9)
    assert math.isclose(gp.estimates[1], 0.691503712734479, rel_tol=1e-9)

    h_post = so.post.hypotheses(gp, "b2 - b1 = 0")
    assert math.isclose(h_post.estimates[0], gp.estimates[1] - gp.estimates[0], rel_tol=1e-12)
    vc_gp = gp.vcov()
    assert vc_gp is not None
    expected_se = math.sqrt(vc_gp[0, 0] + vc_gp[1, 1] - 2.0 * vc_gp[0, 1])
    assert math.isclose(h_post.std_errors[0], expected_se, rel_tol=1e-12)

    # Nonlinear hypotheses + Schuirmann TOST identity
    h_nl = so.post.hypotheses(
        so_glm,
        ["treat + 2 * treat:x = 0", "exp(x) - 1 = 0", "treat / x = -1"],
        equivalence=(-3.5, 3.5),
    )
    assert len(h_nl) == 3
    tidy_h = h_nl.tidy()
    assert math.isclose(tidy_h["tost_p_equiv"][0], 0.023978018692961, rel_tol=1e-7)
    # Schuirmann TOST identity: p_equiv < alpha <=> CI_{1 - 2*alpha} subset (low, high)
    for alpha in (0.01, 0.05, 0.10):
        z_a = sp_stats.norm.isf(alpha)
        for k in range(len(h_nl)):
            ci_lo = h_nl.estimates[k] - z_a * h_nl.std_errors[k]
            ci_hi = h_nl.estimates[k] + z_a * h_nl.std_errors[k]
            in_bounds = (ci_lo > -3.5) and (ci_hi < 3.5)
            assert (tidy_h["tost_p_equiv"][k] < alpha) == in_bounds

    # Frozen handle exports: summary, tidy, to_dict, to_pandas, to_polars, vcov
    for handle in (gp, h_nl):
        assert handle.summary().to_markdown()
        assert isinstance(handle.tidy(), dict)
        assert isinstance(handle.to_dict(), dict)
        pd_df = handle.to_pandas()
        assert len(pd_df) == len(handle)
        assert handle.vcov() is not None
        try:
            pl_df = handle.to_polars()
            assert len(pl_df) == len(handle)
        except ImportError:
            pass


def test_poisson_comparisons_all_contrasts_shifts_and_slopes() -> None:
    """Verify all contrast kinds, custom Dual AST contrast, shifts, and elasticity kinds."""
    rng = np.random.default_rng(42)
    n = 120
    x = rng.uniform(0.8, 3.0, size=n)
    z = rng.normal(0.0, 1.0, size=n)
    reg = np.where(np.arange(n) % 3 == 0, "a", np.where(np.arange(n) % 3 == 1, "b", "c"))
    mu = np.exp(0.3 + 0.4 * x - 0.2 * z + 0.3 * (reg == "b") - 0.25 * (reg == "c"))
    y = rng.poisson(mu).astype(np.float64)
    df = pd.DataFrame({"y": y, "x": x, "z": z, "reg": reg})
    data = {"y": y, "x": x, "z": z, "reg": reg.tolist()}

    so_pois = so.reg.fit_glm_formula(
        "y ~ log(x) + I(x^2) + z + reg", data, family="poisson", link="log"
    )
    sm_pois = smf.glm(
        "y ~ np.log(x) + I(x**2) + z + C(reg)", data=df, family=sm.families.Poisson()
    ).fit(tol=1e-13)
    theta = sm_pois.params.to_numpy()
    vcov_sm = sm_pois.cov_params().to_numpy()

    # Exact unit-level slopes against independent analytical formula for Poisson log-link
    # Note: parameter order in statoxide vs statsmodels differs only by categorical placement;
    # evaluate using statoxide's own fitted beta + independent FD Jacobian on log-link.
    b = so_pois.coefficients
    v = so_pois.vcov()

    def _design(xv: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                np.ones_like(xv),
                np.log(xv),
                xv**2,
                z,
                (reg == "b").astype(float),
                (reg == "c").astype(float),
            ]
        )

    def _ddesign_dx(xv: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                np.zeros_like(xv),
                1.0 / xv,
                2.0 * xv,
                np.zeros_like(xv),
                np.zeros_like(xv),
                np.zeros_like(xv),
            ]
        )

    # Verify predictions vs statsmodels
    p_so = so.post.predictions(so_pois, data)
    assert np.allclose(p_so.estimates, sm_pois.predict(df).to_numpy(), rtol=1e-9, atol=1e-10)
    assert np.allclose(theta.sum(), b.sum(), rtol=1e-8)
    assert np.allclose(np.trace(vcov_sm), np.trace(v), rtol=1e-7)

    # All 4 slope kinds against independent FD oracle
    for kind in ("dydx", "eyex", "eydx", "dyex"):
        slp_u = so.post.slopes(so_pois, data, "x", kind=kind, compute_vcov=False)
        slp_a = so.post.avg_slopes(so_pois, data, "x", kind=kind)

        def _avg_slope_fn(th: np.ndarray, k: str = kind) -> float:
            eta = _design(x) @ th
            deta = _ddesign_dx(x) @ th
            yv = np.exp(eta)
            sv = yv * deta
            if k == "dydx":
                psi = sv
            elif k == "eyex":
                psi = x * sv / yv
            elif k == "eydx":
                psi = sv / yv
            else:
                psi = x * sv
            return float(np.mean(psi))

        exp_est = _avg_slope_fn(b)
        exp_grad = _central_fd_grad(_avg_slope_fn, b)
        exp_se = math.sqrt(float(exp_grad @ v @ exp_grad))
        assert math.isclose(slp_a.estimates[0], exp_est, rel_tol=1e-11, abs_tol=1e-12)
        assert math.isclose(slp_a.std_errors[0], exp_se, rel_tol=1e-7, abs_tol=1e-9)
        assert math.isclose(float(np.mean(slp_u.estimates)), exp_est, rel_tol=1e-11)

    # Scale equivariance: x -> 8 * x scales dydx by 1/8, keeps eyex invariant
    data_8x = {"y": y, "x": 8.0 * x, "z": z, "reg": reg.tolist()}
    so_pois_8x = so.reg.fit_glm_formula("y ~ x + z", data_8x, family="poisson", link="log")
    so_pois_1x = so.reg.fit_glm_formula("y ~ x + z", data, family="poisson", link="log")
    dydx_1 = so.post.avg_slopes(so_pois_1x, data, "x", kind="dydx").estimates[0]
    dydx_8 = so.post.avg_slopes(so_pois_8x, data_8x, "x", kind="dydx").estimates[0]
    eyex_1 = so.post.avg_slopes(so_pois_1x, data, "x", kind="eyex").estimates[0]
    eyex_8 = so.post.avg_slopes(so_pois_8x, data_8x, "x", kind="eyex").estimates[0]
    assert math.isclose(dydx_8 * 8.0, dydx_1, rel_tol=1e-11)
    assert math.isclose(eyex_8, eyex_1, rel_tol=1e-11)

    # All Poisson-valid comparison contrasts + custom Dual AST contrast + shifts
    for contrast in ("difference", "ratio", "ratio_avg", "ln_ratio", "ln_ratio_avg", "lift", "lift_avg"):
        r_cmp = so.post.avg_comparisons(so_pois, data, "x", shift=0.5, contrast=contrast)
        assert np.all(np.isfinite(r_cmp.estimates)) and np.all(r_cmp.std_errors > 0.0)

    # Custom contrast `(p1 - p0) / (p1 + p0)` against independent FD oracle
    c_cust = so.post.avg_comparisons(
        so_pois, data, "x", shift="unit", contrast="(p1 - p0) / (p1 + p0)"
    )

    def _cust_fn(th: np.ndarray) -> float:
        p0 = np.exp(_design(x) @ th)
        p1 = np.exp(_design(x + 1.0) @ th)
        return float(np.mean((p1 - p0) / (p1 + p0)))

    assert math.isclose(c_cust.estimates[0], _cust_fn(b), rel_tol=1e-11)
    g_cust = _central_fd_grad(_cust_fn, b)
    assert math.isclose(c_cust.std_errors[0], math.sqrt(float(g_cust @ v @ g_cust)), rel_tol=1e-7)

    # Unit comparisons & factor shifts (`reference`, `pairwise`, `sequential`, explicit levels)
    u_cmp = so.post.comparisons(so_pois, data, "x", shift="sd", contrast="difference")
    assert len(u_cmp) == n
    for sh in ("iqr", "minmax"):
        assert so.post.avg_comparisons(so_pois, data, "x", shift=sh).std_errors[0] > 0.0
    assert len(so.post.avg_comparisons(so_pois, data, "reg", shift="reference")) == 2
    assert len(so.post.avg_comparisons(so_pois, data, "reg", shift="pairwise")) == 3
    assert len(so.post.avg_comparisons(so_pois, data, "reg", shift="sequential")) == 2
    assert len(so.post.avg_comparisons(so_pois, data, "reg", shift=("a", "c"))) == 1

    # Odds-ratio & ln-odds-ratio on Binomial Logit
    df_adr = _adr006_df()
    d_adr = {k: df_adr[k].to_numpy() for k in df_adr.columns}
    logit_fit = so.reg.fit_glm_formula("y_bin ~ treat + x", d_adr, family="binomial", link="logit")
    for c_or in ("odds_ratio", "odds_ratio_avg", "ln_odds_ratio", "ln_odds_ratio_avg"):
        res_or = so.post.avg_comparisons(logit_fit, d_adr, "treat", shift=(0.0, 1.0), contrast=c_or)
        assert np.isfinite(res_or.estimates[0]) and res_or.std_errors[0] > 0.0
    # In additive logit `y ~ treat + x`, unit ln_odds_ratio for treat 0->1 equals beta_treat exactly!
    lor = so.post.avg_comparisons(
        logit_fit, d_adr, "treat", shift=(0.0, 1.0), contrast="ln_odds_ratio"
    )
    assert math.isclose(lor.estimates[0], logit_fit.coefficients[1], rel_tol=1e-11)
    assert math.isclose(lor.std_errors[0], logit_fit.std_errors[1], rel_tol=1e-11)


def test_splines_panel_iv_cox_aft_and_datagrid_modes() -> None:
    """Verify splines, FE-OLS, IV, Cox PH, AFT, and all three datagrid modes."""
    rng = np.random.default_rng(77)
    n = 90
    x1 = rng.uniform(0.5, 4.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    firm = [f"f{i % 6}" for i in range(n)]
    z = rng.normal(0.0, 1.0, size=n)
    endog = 0.9 * z + 0.3 * x1 + rng.normal(0.0, 0.3, size=n)
    y = (
        1.0
        + 0.8 * np.sin(x1)
        + 1.5 * x1
        - 0.6 * x2
        + 2.0 * endog
        + np.array([(i % 6) * 1.2 for i in range(n)])
        + rng.normal(0.0, 0.2, size=n)
    )

    # 1. Spline formula (`bs`, `ns`) exact slope vs FD
    spl_data = {"y": y, "x1": x1, "x2": x2}
    spl_fit = so.reg.fit_ols_formula("y ~ bs(x1, df=4) + ns(x2, df=3)", spl_data)
    slp_spl = so.post.avg_slopes(spl_fit, spl_data, "x1", kind="dydx")
    # Independent finite-difference derivative w.r.t. x1 on predictions
    eps = 1e-6
    p_hi = so.post.predictions(spl_fit, {"x1": x1 + eps, "x2": x2}).estimates
    p_lo = so.post.predictions(spl_fit, {"x1": x1 - eps, "x2": x2}).estimates
    assert math.isclose(slp_spl.estimates[0], float(np.mean((p_hi - p_lo) / (2 * eps))), rel_tol=1e-6)

    # 2. FE-OLS: refuse scale="response" when absorbed_dof > 0; support scale="link"
    fe_data = {"y": y, "x1": x1, "x2": x2, "firm": firm}
    fe_fit = so.panel.fit_fe_ols_formula("y ~ x1 + x2 | firm", fe_data)
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fe_fit, fe_data, scale="response")
    fe_slp = so.post.avg_slopes(fe_fit, fe_data, "x1", scale="link")
    assert math.isclose(fe_slp.estimates[0], fe_fit.coefficients[0], rel_tol=1e-12)
    assert math.isclose(fe_slp.std_errors[0], fe_fit.std_errors[0], rel_tol=1e-12)

    # 3. IV (2SLS): include_iv_endog_in_predictors == True
    iv_data = {"y": y, "x1": x1, "x2": x2, "endog": endog, "z": z}
    iv_fit = so.panel.fit_iv_formula("y ~ x1 + x2 | (endog ~ z)", iv_data)
    iv_slp = so.post.avg_slopes(iv_fit, iv_data, "endog")
    idx_endog = iv_fit.col_names.index("endog")
    assert math.isclose(iv_slp.estimates[0], iv_fit.coefficients[idx_endog], rel_tol=1e-12)
    assert math.isclose(iv_slp.std_errors[0], iv_fit.std_errors[idx_endog], rel_tol=1e-12)

    # 4. Cox PH & AFT (Weibull): Response == exp(Link)
    dur = np.exp(1.2 + 0.35 * x1 - 0.25 * x2) * rng.uniform(0.4, 1.8, size=n)
    ev = np.array([i % 5 != 0 for i in range(n)], dtype=bool)
    surv_data = {"time": dur, "event": ev, "x1": x1, "x2": x2}

    cox_fit = so.survival.fit_cox_ph_formula("x1 + x2", surv_data, "time", "event")
    cox_r = so.post.predictions(cox_fit, surv_data, scale="response")
    cox_l = so.post.predictions(cox_fit, surv_data, scale="link")
    assert np.allclose(cox_r.estimates, np.exp(cox_l.estimates), rtol=1e-12)
    assert np.allclose(
        cox_r.estimates, cox_fit.predict(np.column_stack([x1, x2]), kind="risk"), rtol=1e-11
    )
    cox_slp = so.post.avg_slopes(cox_fit, surv_data, "x1", scale="response")
    assert math.isclose(
        cox_slp.estimates[0], float(np.mean(cox_r.estimates * cox_fit.coef[0])), rel_tol=1e-11
    )

    aft_fit = so.survival.fit_aft_formula("x1 + x2", surv_data, "time", "event", family="weibull")
    aft_r = so.post.predictions(aft_fit, surv_data, scale="response")
    aft_l = so.post.predictions(aft_fit, surv_data, scale="link")
    assert np.allclose(aft_r.estimates, np.exp(aft_l.estimates), rtol=1e-12)
    aft_h = so.post.hypotheses(aft_fit, ["x1 = 0", "`log(sigma)` = 0"])
    assert len(aft_h) == 2

    # 5. datagrid modes: mean_or_mode, balanced, counterfactual (+ return_weights=True)
    g_data = {
        "x1": x1[:10],
        "x2": x2[:10],
        "grp": ["a", "a", "b", "b", "b", "a", "b", "a", "b", "b"],
    }
    w10 = np.array([1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 1.0])
    dg_mm = so.post.datagrid(g_data, {"x1": [1.0, 2.0]}, mode="mean_or_mode", weights=w10)
    assert len(dg_mm["x1"]) == 2
    assert math.isclose(dg_mm["x2"][0], float(np.average(x2[:10], weights=w10)), rel_tol=1e-12)

    dg_bal = so.post.datagrid(g_data, {"x1": [1.0, 2.0]}, mode="balanced")
    assert len(dg_bal["x1"]) == 4  # 2 x1 values * 2 grp levels

    dg_cf = so.post.datagrid(
        g_data,
        {"x1": [1.0, 2.0]},
        mode="counterfactual",
        weights=w10,
        weight_type="analytic",
        return_weights=True,
    )
    assert dg_cf["mode"] == "counterfactual"
    assert len(dg_cf["data"]["x1"]) == 20
    assert np.allclose(dg_cf["weights"], np.concatenate([w10, w10]))


def test_adr005_weights_missing_pybool_and_negative_refusal_contracts() -> None:
    """Verify ADR-005 weight/missingness invariants, PyBool guards, and ADR-006 §3 refusals."""
    df = _adr006_df()
    data = {k: df[k].to_numpy() for k in df.columns}
    fit = so.reg.fit_ols_formula("y_lin ~ treat * x", data, vcov_kind="hc0")

    # 1. ADR-005 dyadic weight scaling invariance & dead-row exclusion (x=0 on w=0 dead row in eyex)
    w = np.array([1.0, 2.0, 1.5, 0.5, 3.0, 1.0, 2.5, 1.0, 1.5, 2.0, 0.5, 1.0])
    s1 = so.post.avg_slopes(fit, data, "x", kind="eyex", weights=w, weight_type="analytic")
    s8 = so.post.avg_slopes(fit, data, "x", kind="eyex", weights=8.0 * w, weight_type="analytic")
    assert s1.estimates[0] == s8.estimates[0]
    assert s1.std_errors[0] == s8.std_errors[0]

    # Dead row with x=0 must NOT error in avg_slopes(eyex) and must leave estimate invariant
    data_dead = {
        "treat": np.append(data["treat"], 0.0),
        "x": np.append(data["x"], 0.0),
    }
    w_dead = np.append(w, 0.0)
    s_dead = so.post.avg_slopes(
        fit, data_dead, "x", kind="eyex", weights=w_dead, weight_type="analytic"
    )
    assert math.isclose(s_dead.estimates[0], s1.estimates[0], rel_tol=1e-13)
    assert math.isclose(s_dead.std_errors[0], s1.std_errors[0], rel_tol=1e-13)

    # 2. Missing policies: default Raise, explicit Omit, Propagate rejected, ±Inf always rejected
    data_nan = {"treat": data["treat"].copy(), "x": data["x"].copy()}
    data_nan["x"][0] = np.nan
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fit, data_nan)
    p_omit = so.post.predictions(fit, data_nan, missing="omit")
    assert len(p_omit) == 11
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fit, data_nan, missing="propagate")

    data_inf = {"treat": data["treat"].copy(), "x": data["x"].copy()}
    data_inf["x"][0] = np.inf
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fit, data_inf, missing="omit")

    # 3. Strict PyBool / np.bool_ rejection
    with pytest.raises(TypeError):
        so.post.predictions(fit, data, conf_level=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.predictions(fit, data, null_value=np.bool_(False))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.predictions(fit, data, compute_vcov=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.hypotheses(fit, "x = 0", df=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.hypotheses(fit, "x = 0", equivalence=(False, 1.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.comparisons(fit, data, "x", shift=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.datagrid(data, {"treat": [0.0, 1.0]}, return_weights=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        so.post.avg_predictions(fit, data, weights=[True] * 12)  # type: ignore[arg-type]

    # 4. ADR-006 §3 negative / refusal matrix
    # Zero x in eyex / dyex
    data_x0 = {"treat": np.array([0.0, 1.0]), "x": np.array([0.0, 1.5])}
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit, data_x0, "x", kind="eyex")
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit, data_x0, "x", kind="dyex")

    # Zero predicted y in eyex / eydx and p0 == 0 in ratio / lift
    x_zero = np.array([0.0, 1.0, 2.0, 3.0])
    fit_zero = so.reg.fit_ols_formula("y ~ 0 + x", {"y": 2.0 * x_zero, "x": x_zero})
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit_zero, {"x": np.array([0.0, 1.0])}, "x", kind="eydx")
    with pytest.raises(so.StatOxideError):
        so.post.comparisons(fit_zero, {"x": np.array([0.0, 1.0])}, "x", contrast="ratio")
    with pytest.raises(so.StatOxideError):
        so.post.comparisons(fit_zero, {"x": np.array([0.0, 1.0])}, "x", contrast="lift")
    with pytest.raises(so.StatOxideError):
        so.post.comparisons(fit_zero, {"x": np.array([-1.0, 1.0])}, "x", contrast="ln_ratio")
    with pytest.raises(so.StatOxideError):
        so.post.comparisons(fit_zero, {"x": np.array([1.0, 2.0])}, "x", contrast="odds_ratio")

    # Categorical variable in slopes() refused
    cat_data = {"y": np.arange(8, dtype=float), "g": ["a", "b"] * 4}
    fit_cat = so.reg.fit_ols_formula("y ~ g", cat_data)
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit_cat, cat_data, "g")

    # Non-differentiable kink abs(0)
    abs_data = {"y": np.array([1.0, 2.0, 3.0, 4.0, 5.0]), "x": np.array([-2.0, -1.0, 0.0, 1.0, 2.0])}
    fit_abs = so.reg.fit_ols_formula("y ~ abs(x)", abs_data)
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit_abs, abs_data, "x")

    # Singular hypothesis Jacobians, redundant constraints, unknown param, b0, invalid TOST
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit, "b1 - b1 = 0")
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit, ["x = 0", "2 * x = 0"])
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit, "treatt = 0")
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit, "b0 = 0")
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit, "x = 0", equivalence=(2.0, 1.0))

    # Rank-deficient OLS refused
    x_col = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fit_rank = so.reg.fit_ols_formula(
        "y ~ x1 + x2", {"y": 2.0 * x_col + 1.0, "x1": x_col, "x2": 2.0 * x_col}
    )
    with pytest.raises(so.StatOxideError):
        so.post.avg_slopes(fit_rank, {"x1": x_col, "x2": 2.0 * x_col}, "x1")
    with pytest.raises(so.StatOxideError):
        so.post.hypotheses(fit_rank, "x1 = 0")


def test_phase_c_round1_regressions_s1_to_s5() -> None:
    """Permanent regression tests for Wave A2b-2 Phase C Round 1 findings S1–S5."""
    # S1: CoxPhFit centered partial hazard + shift invariance on calendar-year covariates
    t_s1 = np.arange(1.0, 11.0)
    ev_s1 = np.array([True, True, False, True, True, True, False, True, True, True])
    x_cal = np.array([2000.0, 2001.0, 2002.0, 2000.5, 2001.5, 2002.5, 2003.0, 2001.2, 2002.2, 2003.2])
    df_cal = {"time": t_s1, "status": ev_s1, "x": x_cal}
    df_shift = {"time": t_s1, "status": ev_s1, "x": x_cal - 1998.0}
    cox_cal = so.survival.fit_cox_ph_formula("x", df_cal, "time", "status")
    cox_shift = so.survival.fit_cox_ph_formula("x", df_shift, "time", "status")
    p_cal = so.post.predictions(cox_cal, df_cal, scale="response")
    p_shift = so.post.predictions(cox_shift, df_shift, scale="response")
    assert np.allclose(p_cal.estimates, cox_cal.predict(x_cal.reshape(-1, 1), kind="risk"), rtol=1e-11)
    assert np.allclose(p_cal.estimates, p_shift.estimates, rtol=1e-10)
    assert np.allclose(p_cal.std_errors, p_shift.std_errors, rtol=1e-10)

    # S2: L1-zeroed CoxPhFit raises StatOxideError (SingularMatrix), not SE = 0
    noise = np.array([0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.05, -0.05, 0.15, -0.15])
    df_lasso = {"time": t_s1, "status": ev_s1, "x": x_cal - 2000.0, "noise": noise}
    cox_lasso = so.survival.fit_cox_ph_formula(
        "x + noise", df_lasso, "time", "status", penalizer=2.0, l1_ratio=1.0
    )
    with pytest.raises(so.StatOxideError):
        so.post.avg_slopes(cox_lasso, df_lasso, "noise")

    # S3: Raw-matrix AftFit (generalized_gamma) does not leak nuisance `q` into datagrid
    rng = np.random.default_rng(123)
    n_aft = 40
    x0_aft = rng.normal(0.0, 1.0, size=n_aft)
    dur_aft = np.exp(0.8 + 0.35 * x0_aft) * (0.5 + (np.arange(n_aft) % 5) * 0.25)
    ev_aft = np.array([i % 6 != 0 for i in range(n_aft)], dtype=bool)
    aft_gg = so.survival.fit_aft(
        dur_aft, ev_aft, x0_aft.reshape(-1, 1), family="generalized_gamma"
    )
    dg_nan = so.post.datagrid(
        {"x0": x0_aft, "q": np.full(n_aft, np.nan)}, {"x0": [1.0, 2.0]}, model=aft_gg
    )
    assert len(dg_nan["x0"]) == 2
    assert "q" not in dg_nan
    dg_bal = so.post.datagrid(
        {"x0": x0_aft, "q": [["a", "b", "c", "d", "e"][i % 5] for i in range(n_aft)]},
        {"x0": [1.0, 2.0]},
        model=aft_gg,
        mode="balanced",
    )
    assert len(dg_bal["x0"]) == 2
    assert "q" not in dg_bal

    # S4: GLM Sqrt link rejects eta < 0 and Gamma Inverse link rejects mu <= 0
    x_pos = np.arange(1, 21, dtype=float) * 0.25
    y_pois = np.round((2.0 + 0.6 * x_pos) ** 2)
    y_gam = 1.0 / (0.5 + 0.2 * x_pos)
    fit_sqrt = so.reg.fit_glm_formula(
        "y ~ x", {"y": y_pois, "x": x_pos}, family="poisson", link="sqrt"
    )
    fit_gam = so.reg.fit_glm_formula(
        "y ~ x", {"y": y_gam, "x": x_pos}, family="gamma", link="inverse"
    )
    oob = {"x": np.array([-100.0])}
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fit_sqrt, oob)
    with pytest.raises(so.StatOxideError):
        so.post.slopes(fit_sqrt, oob, "x")
    with pytest.raises(so.StatOxideError):
        so.post.predictions(fit_gam, oob)

    # S5a: Scientific notation in custom contrast expression
    df_adr = _adr006_df()
    d_adr = {k: df_adr[k].to_numpy() for k in df_adr.columns}
    ols_fit = so.reg.fit_ols_formula("y_lin ~ treat + x", d_adr)
    b_ols = ols_fit.coefficients
    v_ols = ols_fit.vcov()
    c_sci = so.post.avg_comparisons(
        ols_fit, d_adr, "x", shift="unit", contrast="(p1 + 1e-4) / (p0 + 1e-4)"
    )

    def _sci_fn(th: np.ndarray) -> float:
        p0 = th[0] + th[1] * d_adr["treat"] + th[2] * d_adr["x"]
        p1 = th[0] + th[1] * d_adr["treat"] + th[2] * (d_adr["x"] + 1.0)
        return float(np.mean((p1 + 1e-4) / (p0 + 1e-4)))

    assert math.isclose(c_sci.estimates[0], _sci_fn(b_ols), rel_tol=1e-11)
    g_sci = _central_fd_grad(_sci_fn, b_ols)
    assert math.isclose(c_sci.std_errors[0], math.sqrt(float(g_sci @ v_ols @ g_sci)), rel_tol=1e-7)

    # S5b: CExpr::Pow domain escape emits InvalidInput (not NumericalInstability)
    x_neg = np.array([-3.0, -2.0, -1.0, 0.0, 1.0])
    fit_neg = so.reg.fit_ols_formula("y ~ x", {"y": 1.0 * x_neg - 2.0, "x": x_neg})
    with pytest.raises(so.StatOxideError, match="invalid input"):
        so.post.comparisons(fit_neg, {"x": x_neg}, "x", contrast="p1 ^ 0.5")

    # S5c: parse_shift accepts (False, True) / (np.bool_, np.bool_) on Bool columns, rejects on numeric
    flag = np.array([i % 2 == 1 for i in range(20)], dtype=bool)
    x_b = np.linspace(-1.0, 1.0, 20)
    y_b = 1.0 + 2.5 * flag.astype(float) + 0.7 * x_b + rng.normal(0.0, 0.1, size=20)
    df_bool = {"y": y_b, "flag": flag, "x": x_b}
    fit_bool = so.reg.fit_ols_formula("y ~ flag + x", df_bool)
    cmp_bool = so.post.avg_comparisons(fit_bool, df_bool, "flag", shift=(False, True))
    cmp_np_bool = so.post.avg_comparisons(
        fit_bool, df_bool, "flag", shift=(np.bool_(False), np.bool_(True))
    )
    assert math.isclose(cmp_bool.estimates[0], fit_bool.coefficients[1], rel_tol=1e-12)
    assert math.isclose(cmp_np_bool.estimates[0], fit_bool.coefficients[1], rel_tol=1e-12)
    with pytest.raises(TypeError):
        so.post.avg_comparisons(fit_bool, df_bool, "x", shift=(False, True))  # type: ignore[arg-type]
