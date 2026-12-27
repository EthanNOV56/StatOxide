"""Expanded Wave 3 ecosystem absorption oracle suite for `so-panel` and `so-tsa`.

Absorbs classic econometrics/financial datasets, mature-ecosystem tests, and edge cases from:
  - `linearmodels` 7.x (`wage_panel`, `munnell`, `card`, `mroz`, `french`; `PanelOLS`,
                        `AbsorbingLS`, `RandomEffects`, `FirstDifferenceOLS`,
                        `IV2SLS`, `IVLIML`, `IVGMM`, `IVGMMCUE`, `SUR`, `IV3SLS`, `FamaMacBeth`)
  - `statsmodels` 0.15.x (`grunfeld`, `macrodata`, `sunspots`, `nile`, `co2`, `danish_data`,
                          `elec_equip`, `interest_inflation`; `stattools`, `acorr_ljungbox`,
                          `STL`, `MSTL`, `cffilter`, `UnobservedComponents`, `DynamicFactor`,
                          `SARIMAX`, `ETSModel`, `ThetaModel`, `VECM`, `coint_johansen`,
                          `SVAR`, `OLS` HAC, `MarkovRegression`)
  - `arch` 9.x (`sp500`, `nasdaq`, `vix`, `core_cpi`; `unitroot.{ADF,DFGLS,ZivotAndrews}`,
                `arch_model`, `EWMAVariance`, `bootstrap.{SPA,MCS}`)
  - `scipy.optimize.linprog` & `scipy.stats` (exact LP HonestDiD, GRS, weak-IV diagnostics)
  - Live `R` (`stats::{Box.test,stl,arima}`, `datasets::{AirPassengers,Nile,co2,lynx,sunspot.year}`)
  - Exact analytical/matrix-algebra ground truth for Dynamic Panel GMM, staggered DiD,
    Synthetic Control / SDID / ASCM, Sharp/Fuzzy RDD, DCC-GARCH, Realized Kernel, and BNS jump test.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import statsmodels.api as sm
from arch import arch_model
from arch.bootstrap import MCS, SPA
from arch.data import core_cpi, nasdaq, sp500, vix
from arch.unitroot import ADF, DFGLS, ZivotAndrews, engle_granger
from arch.univariate import ConstantMean, EWMAVariance
from linearmodels.datasets import card, french, mroz, munnell, wage_panel
from linearmodels.iv import IV2SLS, IVGMM, IVGMMCUE, IVLIML, AbsorbingLS
from linearmodels.panel import FamaMacBeth as LM_FamaMacBeth
from linearmodels.panel import FirstDifferenceOLS, PanelOLS, RandomEffects
from linearmodels.system import IV3SLS, SUR
from scipy import optimize, special, stats
from statsmodels.datasets import (
    co2 as sm_co2,
)
from statsmodels.datasets import (
    danish_data,
    elec_equip,
    grunfeld,
    interest_inflation,
    macrodata,
    nile,
    sunspots,
)
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa import stattools
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.filters.cf_filter import cffilter
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.seasonal import MSTL, STL
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.vector_ar.svar_model import SVAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


def _r_vec(arr: np.ndarray | list[float]) -> str:
    return "c(" + ",".join(f"{float(v):.17g}" for v in arr) + ")"


def _run_r_json(r_body: str) -> dict[str, Any]:
    wrapper = f"""
options(digits = 17, scipen = 999)
fmt_num <- function(x) {{
  if (is.na(x) || is.nan(x)) return("null")
  if (is.infinite(x)) return(if (x > 0) '"Inf"' else '"-Inf"')
  sprintf("%.17g", x)
}}
to_json_vec <- function(v) {{
  paste0("[", paste(vapply(as.numeric(v), fmt_num, character(1)), collapse = ","), "]")
}}
{r_body}
"""
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-"],
        input=wrapper,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _load_r_series(expr: str) -> np.ndarray:
    res = _run_r_json(f"cat(sprintf('{{\"v\":%s}}', to_json_vec({expr})))")
    return np.asarray(res["v"], dtype=float)


# ============================================================================
# Part A: `so-panel` Ecosystem Absorption (`linearmodels` classic datasets &
#         exact analytical / econometric ground truth)
# ============================================================================


def test_fe_ols_wage_panel_munnell_grunfeld_wls_3way_nested_dof_vcov_and_arrow_parity() -> None:
    # 1. Wooldridge `wage_panel`: weighted 2-way HDFE WLS vs linearmodels.PanelOLS
    wp = wage_panel.load()
    wp_idx = wp.set_index(["nr", "year"])
    rng = np.random.default_rng(42)
    w = rng.uniform(0.5, 2.0, size=len(wp))
    y = wp["lwage"].to_numpy(float)
    x_wp = wp[["expersq", "married", "union"]].to_numpy(float)
    ent = pd.factorize(wp["nr"])[0]
    yr = pd.factorize(wp["year"])[0]
    occ = pd.factorize(wp["occupation"])[0]

    lm_wls = PanelOLS(
        wp_idx["lwage"],
        wp_idx[["expersq", "married", "union"]],
        entity_effects=True,
        time_effects=True,
        weights=pd.Series(w, index=wp_idx.index),
    ).fit()
    so_wls = so.panel.fit_fe_ols(y, x_wp, [ent, yr], weights=w)
    _assert_close(so_wls.coefficients, lm_wls.params.values, rtol=1e-12, atol=1e-12, label="WLS")
    _assert_close(so_wls.std_errors, lm_wls.std_errors.values, rtol=1e-12, atol=1e-12)

    # 2. Exact `nested_fe_dof_adjust=True` vs `False` DoF formula verification on `wage_panel`
    so_cl_f = so.panel.fit_fe_ols(
        y, x_wp, [ent, yr], vcov="clustered", clusters=ent, nested_fe_dof_adjust=False
    )
    so_cl_t = so.panel.fit_fe_ols(
        y, x_wp, [ent, yr], vcov="clustered", clusters=ent, nested_fe_dof_adjust=True
    )
    lm_cl_f = PanelOLS(
        wp_idx["lwage"],
        wp_idx[["expersq", "married", "union"]],
        entity_effects=True,
        time_effects=True,
    ).fit(cov_type="clustered", cluster_entity=True, group_debias=True, debiased=True)
    _assert_close(
        so_cl_f.std_errors, lm_cl_f.std_errors.values, rtol=1e-12, atol=1e-12, label="cl(F)"
    )
    # Entity FE is nested inside entity clusters; non-nested time FE has `n_yr` absorbed DoF
    n_obs = so_cl_t.n_obs
    k_reg = x_wp.shape[1]
    n_yr = len(np.unique(yr))
    expected_se_ratio = np.sqrt((n_obs - k_reg - so_cl_f.absorbed_dof) / (n_obs - k_reg - n_yr))
    _assert_close(
        so_cl_t.std_errors / so_cl_f.std_errors,
        np.full(k_reg, expected_se_ratio),
        rtol=1e-12,
        atol=1e-12,
        label="nested_fe_dof_adjust exact ratio",
    )

    # 3. 3-way HDFE (`nr + year + occupation`) on `wage_panel` vs `linearmodels.iv.AbsorbingLS`
    absorb_df = pd.DataFrame(
        {
            "nr": pd.Categorical(wp["nr"]),
            "year": pd.Categorical(wp["year"]),
            "occ": pd.Categorical(wp["occupation"]),
        }
    )
    als = AbsorbingLS(wp["lwage"], wp[["expersq", "married", "union"]], absorb=absorb_df).fit(
        cov_type="unadjusted", debiased=True
    )
    so_3fe = so.panel.fit_fe_ols(y, x_wp, [ent, yr, occ])
    assert int(so_3fe.df_resid) == int(als.df_resid)
    _assert_close(so_3fe.coefficients, als.params.values, rtol=1e-12, atol=1e-12, label="3FE")
    _assert_close(so_3fe.std_errors, als.std_errors.values, rtol=1e-12, atol=1e-12, label="3FE")

    # 4. Classic `grunfeld` panel: `hc0`/`hc1` FE parity, absorbed-FE `hc2..hc4` refusal (ADR-007),
    #    unabsorbed `hc2..hc4` parity vs `sm.OLS`, and Bartlett `hac` verification
    gr = grunfeld.load_pandas().data
    yg = gr["invest"].to_numpy(float)
    xg = gr[["value", "capital"]].to_numpy(float)
    fg = pd.factorize(gr["firm"])[0]
    yt = yg - gr.groupby("firm")["invest"].transform("mean").to_numpy(float)
    xt = xg - gr.groupby("firm")[["value", "capital"]].transform("mean").to_numpy(float)
    ols_dem = sm.OLS(yt, xt).fit()
    d_firm = pd.get_dummies(gr["firm"], drop_first=False, dtype=float).to_numpy()
    ols_full = sm.OLS(yg, np.hstack([xg, d_firm])).fit()

    for vcov_name, sm_name in [("hc0", "HC0"), ("hc1", "HC1")]:
        so_hc = so.panel.fit_fe_ols(yg, xg, [fg], vcov=vcov_name)
        _assert_close(
            so_hc.std_errors,
            ols_full.get_robustcov_results(cov_type=sm_name).bse[:2],
            rtol=1e-11,
            atol=1e-11,
            label=f"Grunfeld FE {vcov_name}",
        )

    # ADR-007: absorbed FEs (absorbed_dof > 0) refuse leverage-adjusted HC2/HC3/HC4
    for bad_hc in ("hc2", "hc3", "hc4"):
        with pytest.raises(so.StatOxideError):
            so.panel.fit_fe_ols(yg, xg, [fg], vcov=bad_hc)

    # Unabsorbed (fe_groups=[], absorbed_dof == 0) permits HC2/HC3/HC4 matching sm.OLS
    for vcov_name, sm_name in [("hc2", "HC2"), ("hc3", "HC3")]:
        so_hc_unabs = so.panel.fit_fe_ols(yt, xt, [], vcov=vcov_name)
        _assert_close(
            so_hc_unabs.std_errors,
            ols_dem.get_robustcov_results(cov_type=sm_name).bse,
            rtol=1e-11,
            atol=1e-11,
            label=f"Grunfeld unabsorbed {vcov_name}",
        )

    # Exact HC4 formula (Cribari-Neto 2004) on unabsorbed design:
    # omega_i = e_i^2 / (1 - h_ii)^{min(4, n * h_ii / k)}
    so_hc4 = so.panel.fit_fe_ols(yt, xt, [], vcov="hc4")
    xtx_inv = np.linalg.inv(xt.T @ xt)
    h_ii = np.einsum("ij,jk,ik->i", xt, xtx_inv, xt)
    e_g = yt - xt @ so_hc4.coefficients
    delta_i = np.minimum(4.0, len(yg) * h_ii / xt.shape[1])
    w_hc4 = (e_g**2) / ((1.0 - h_ii) ** delta_i)
    v_hc4 = xtx_inv @ ((xt * w_hc4[:, None]).T @ xt) @ xtx_inv
    _assert_close(
        so_hc4.std_errors,
        np.sqrt(np.diag(v_hc4)),
        rtol=1e-11,
        atol=1e-11,
        label="Grunfeld unabsorbed HC4",
    )

    so_hac = so.panel.fit_fe_ols(yg, xg, [fg], vcov="hac", hac_lags=3, hac_kernel="bartlett")
    sm_hac = ols_dem.get_robustcov_results(cov_type="HAC", maxlags=3, use_correction=False)
    _assert_close(so_hac.std_errors, sm_hac.bse, rtol=1e-11, atol=1e-11, label="Grunfeld HAC")

    # 5. Classic `munnell` public-capital panel: Pandas / Polars / PyArrow formula parity
    mn = munnell.load()
    mn["lgsp"] = np.log(mn["GSP"])
    mn["lpcap"] = np.log(mn["P_CAP"])
    mn["lpc"] = np.log(mn["PC"])
    mn["lemp"] = np.log(mn["EMP"])
    mn["state_id"] = pd.factorize(mn["STATE"])[0]
    mn["yr_id"] = pd.factorize(mn["YR"])[0]
    mn_sub = mn[["lgsp", "lpcap", "lpc", "lemp", "UNEMP", "state_id", "yr_id"]]
    formula_mn = "lgsp ~ lpcap + lpc + lemp + UNEMP | state_id + yr_id"

    mn_idx = mn.set_index(["STATE", "YR"])
    lm_mn = PanelOLS(
        mn_idx["lgsp"],
        mn_idx[["lpcap", "lpc", "lemp", "UNEMP"]],
        entity_effects=True,
        time_effects=True,
    ).fit()
    so_pd = so.panel.fit_fe_ols_formula(formula_mn, mn_sub)
    so_pl = so.panel.fit_fe_ols_formula(formula_mn, pl.from_pandas(mn_sub))
    so_pa = so.panel.fit_fe_ols_formula(
        formula_mn, pa.Table.from_pandas(mn_sub, preserve_index=False)
    )
    for lbl, fit in (("Pandas", so_pd), ("Polars", so_pl), ("PyArrow", so_pa)):
        _assert_close(fit.coefficients, lm_mn.params.values, rtol=1e-12, atol=1e-12, label=lbl)
        _assert_close(fit.std_errors, lm_mn.std_errors.values, rtol=1e-12, atol=1e-12, label=lbl)


def test_random_effects_unbalanced_wage_panel_all_methods_and_robust_clustered_vcov() -> None:
    wp = wage_panel.load()
    rng = np.random.default_rng(123)
    keep = rng.uniform(size=len(wp)) > 0.2
    wp_u = wp.loc[keep].copy()
    counts = wp_u["nr"].value_counts()
    wp_u = wp_u[wp_u["nr"].isin(counts[counts >= 2].index)].copy()
    wp_u_idx = wp_u.set_index(["nr", "year"])

    x_cols = ["expersq", "married", "union", "educ"]
    y_u = wp_u["lwage"].to_numpy(float)
    x_u = np.column_stack([np.ones(len(wp_u)), wp_u[x_cols].to_numpy(float)])
    ent_u = pd.factorize(wp_u["nr"])[0]
    df_exog = wp_u_idx[x_cols].copy()
    df_exog.insert(0, "const", 1.0)

    # 1. Unbalanced Swamy-Arora vs linearmodels.RandomEffects (classical, HC1, entity-clustered)
    lm_re = RandomEffects(wp_u_idx["lwage"], df_exog).fit()
    so_re = so.panel.fit_random_effects(y_u, x_u, ent_u, method="swamy_arora")
    _assert_close(so_re["coefficients"], lm_re.params.values, rtol=1e-11, atol=1e-11, label="RE b")
    _assert_close(so_re["std_errors"], lm_re.std_errors.values, rtol=1e-11, atol=1e-11, label="RE")
    _assert_close(so_re["sigma_u2"], lm_re.variance_decomposition.Residual, rtol=1e-11, atol=1e-11)
    _assert_close(
        so_re["sigma_alpha2"], lm_re.variance_decomposition.Effects, rtol=1e-11, atol=1e-11
    )
    _assert_close(
        so_re["rho"],
        lm_re.variance_decomposition["Percent due to Effects"],
        rtol=1e-11,
        atol=1e-11,
    )

    lm_rob = RandomEffects(wp_u_idx["lwage"], df_exog).fit(cov_type="robust", debiased=True)
    so_rob = so.panel.fit_random_effects(y_u, x_u, ent_u, method="swamy_arora", vcov="hc1")
    _assert_close(so_rob["std_errors"], lm_rob.std_errors.values, rtol=1e-11, atol=1e-11)

    lm_cl = RandomEffects(wp_u_idx["lwage"], df_exog).fit(
        cov_type="clustered", cluster_entity=True, debiased=True, group_debias=True
    )
    so_cl = so.panel.fit_random_effects(
        y_u, x_u, ent_u, method="swamy_arora", vcov="clustered", clusters=ent_u
    )
    _assert_close(so_cl["std_errors"], lm_cl.std_errors.values, rtol=1e-11, atol=1e-11)

    # 2. Exact analytical verification of Wallace-Hussain & Nerlove on balanced & unbalanced subsets
    for label, df_sub in [
        ("balanced", wp.iloc[:800].copy()),
        ("unbalanced", wp.iloc[:800].drop(index=range(0, 800, 11)).copy()),
    ]:
        ys = df_sub["lwage"].to_numpy(float)
        xs = np.column_stack([np.ones(len(df_sub)), df_sub[x_cols].to_numpy(float)])
        es = pd.factorize(df_sub["nr"])[0]
        n_s, k_s = xs.shape
        g_s = len(np.unique(es))
        ti = np.bincount(es).astype(float)

        y_bar = np.bincount(es, weights=ys) / ti
        x_bar = np.column_stack([np.bincount(es, weights=xs[:, j]) / ti for j in range(k_s)])

        # Pooled OLS residuals for Wallace-Hussain
        e_ols = ys - xs @ np.linalg.lstsq(xs, ys, rcond=None)[0]
        e_ols_bar = np.bincount(es, weights=e_ols) / ti
        e_ols_w = e_ols - e_ols_bar[es]
        s2_u_wh = float(e_ols_w @ e_ols_w) / (n_s - g_s)
        t_harm = g_s / float(np.sum(1.0 / ti))
        s2_a_wh = max(0.0, float(np.sum(e_ols_bar**2)) / g_s - s2_u_wh / t_harm)

        so_wh = so.panel.fit_random_effects(ys, xs, es, method="wallace_hussain")
        _assert_close(so_wh["sigma_u2"], s2_u_wh, rtol=1e-11, atol=1e-11, label=f"WH su2 {label}")
        _assert_close(
            so_wh["sigma_alpha2"], s2_a_wh, rtol=1e-11, atol=1e-11, label=f"WH sa2 {label}"
        )

        # Within FE residuals for Nerlove
        y_w = ys - y_bar[es]
        x_w = xs - x_bar[es]
        keep_w = np.linalg.norm(x_w, axis=0) > 1e-10
        b_fe = np.linalg.lstsq(x_w[:, keep_w], y_w, rcond=None)[0]
        e_fe = y_w - x_w[:, keep_w] @ b_fe
        s2_u_ner = float(e_fe @ e_fe) / n_s
        alpha_hat = y_bar - x_bar[:, keep_w] @ b_fe
        s2_a_ner = float(np.var(alpha_hat, ddof=1))

        so_ner = so.panel.fit_random_effects(ys, xs, es, method="nerlove")
        _assert_close(
            so_ner["sigma_u2"], s2_u_ner, rtol=1e-11, atol=1e-11, label=f"Nerlove su2 {label}"
        )
        _assert_close(
            so_ner["sigma_alpha2"], s2_a_ner, rtol=1e-11, atol=1e-11, label=f"Nerlove sa2 {label}"
        )

        # Verify exact quasi-demeaned GLS coefficients from (s2_u_ner, s2_a_ner)
        theta_i = 1.0 - np.sqrt(s2_u_ner / (s2_u_ner + ti * s2_a_ner))
        y_gls = ys - theta_i[es] * y_bar[es]
        x_gls = xs - theta_i[es, None] * x_bar[es]
        b_gls = np.linalg.lstsq(x_gls, y_gls, rcond=None)[0]
        _assert_close(
            so_ner["coefficients"], b_gls, rtol=1e-11, atol=1e-11, label=f"Nerlove GLS b {label}"
        )


def test_first_difference_time_gaps_and_vcov_vs_linearmodels() -> None:
    wp = wage_panel.load()
    # Drop year 1983 for half of all individuals to create interior time gaps
    wp_gap = wp[~((wp["nr"] % 2 == 0) & (wp["year"] == 1983))].copy()
    wp_gap_idx = wp_gap.set_index(["nr", "year"])
    y_g = wp_gap["lwage"].to_numpy(float)
    x_g = wp_gap[["expersq", "married", "union"]].to_numpy(float)
    e_g = pd.factorize(wp_gap["nr"])[0]
    t_g = (wp_gap["year"] - wp_gap["year"].min()).to_numpy(int)

    # 1. require_consecutive=True matches linearmodels.FirstDifferenceOLS exactly
    lm_fd = FirstDifferenceOLS(
        wp_gap_idx["lwage"], wp_gap_idx[["expersq", "married", "union"]]
    ).fit()
    so_fd_c = so.panel.fit_first_difference(y_g, x_g, e_g, t_g, require_consecutive=True)
    assert so_fd_c["n_obs"] == lm_fd.nobs
    _assert_close(so_fd_c["coefficients"], lm_fd.params.values, rtol=1e-12, atol=1e-12)
    _assert_close(so_fd_c["std_errors"], lm_fd.std_errors.values, rtol=1e-12, atol=1e-12)

    # HC1 and entity-clustered SEs under time gaps
    lm_hc = FirstDifferenceOLS(
        wp_gap_idx["lwage"], wp_gap_idx[["expersq", "married", "union"]]
    ).fit(cov_type="robust", debiased=True)
    so_hc = so.panel.fit_first_difference(y_g, x_g, e_g, t_g, require_consecutive=True, vcov="hc1")
    _assert_close(so_hc["std_errors"], lm_hc.std_errors.values, rtol=1e-12, atol=1e-12)

    lm_cl = FirstDifferenceOLS(
        wp_gap_idx["lwage"], wp_gap_idx[["expersq", "married", "union"]]
    ).fit(cov_type="clustered", cluster_entity=True, group_debias=True, debiased=True)
    so_cl = so.panel.fit_first_difference(
        y_g, x_g, e_g, t_g, require_consecutive=True, vcov="clustered", clusters=e_g
    )
    _assert_close(so_cl["std_errors"], lm_cl.std_errors.values, rtol=1e-12, atol=1e-12)

    # 2. require_consecutive=False bridges across interior gaps (strictly more rows, exact OLS)
    so_fd_nc = so.panel.fit_first_difference(y_g, x_g, e_g, t_g, require_consecutive=False)
    assert so_fd_nc["n_obs"] > so_fd_c["n_obs"]
    dy_list, dx_list = [], []
    for _, grp in wp_gap.sort_values(["nr", "year"]).groupby("nr", sort=False):
        yv = grp["lwage"].to_numpy(float)
        xv = grp[["expersq", "married", "union"]].to_numpy(float)
        if len(yv) >= 2:
            dy_list.append(np.diff(yv))
            dx_list.append(np.diff(xv, axis=0))
    dy_all = np.concatenate(dy_list)
    dx_all = np.vstack(dx_list)
    assert so_fd_nc["n_obs"] == len(dy_all)
    b_nc = np.linalg.lstsq(dx_all, dy_all, rcond=None)[0]
    _assert_close(so_fd_nc["coefficients"], b_nc, rtol=1e-12, atol=1e-12, label="FD non-consec")


def test_iv_mroz_and_card_estimators_vcov_weights_formula_and_weak_iv_diagnostics() -> None:
    # 1. Wooldridge `mroz`: lwage ~ 1 + exper + expersq + [educ ~ fatheduc + motheduc]
    mr = mroz.load().dropna(
        subset=["lwage", "exper", "expersq", "educ", "fatheduc", "motheduc", "age"]
    )
    y_m = mr["lwage"].to_numpy(float)
    exog_m = np.column_stack([np.ones(len(mr)), mr[["exper", "expersq"]].to_numpy(float)])
    endog_m = mr[["educ"]].to_numpy(float)
    z_m = mr[["fatheduc", "motheduc"]].to_numpy(float)
    x_full = np.hstack([exog_m, endog_m])
    z_full = np.hstack([exog_m, z_m])

    # 2SLS homoskedastic, HC1, clustered, HAC, and weighted WLS vs linearmodels.IV2SLS
    lm_2sls = IV2SLS(y_m, exog_m, endog_m, z_m).fit(cov_type="unadjusted", debiased=True)
    so_2sls = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, estimator="2sls", vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_2sls.coefficients, lm_2sls.params.values, rtol=1e-11, atol=1e-11)
    _assert_close(so_2sls.std_errors, lm_2sls.std_errors.values, rtol=1e-11, atol=1e-11)
    _assert_close(
        so_2sls.diagnostics["first_stage_f"],
        lm_2sls.first_stage.diagnostics["f.stat"].values,
        rtol=1e-10,
        atol=1e-10,
    )
    _assert_close(
        so_2sls.diagnostics["cragg_donald_f"],
        float(lm_2sls.first_stage.diagnostics["f.stat"].iloc[0]),
        rtol=1e-10,
        atol=1e-10,
    )
    _assert_close(
        so_2sls.diagnostics["overid_test"]["statistic"],
        lm_2sls.sargan.stat,
        rtol=1e-10,
        atol=1e-10,
    )
    _assert_close(
        so_2sls.diagnostics["endogeneity_test"]["statistic"],
        lm_2sls.wu_hausman().stat,
        rtol=1e-10,
        atol=1e-10,
    )

    # Verify exact Anderson-Rubin CI quadratic boundaries: AR_F(lower) == AR_F(upper) == F_crit
    ar_ci = so_2sls.diagnostics["anderson_rubin_ci"]
    assert ar_ci is not None and not so_2sls.diagnostics["anderson_rubin_ci_unbounded"]
    m_ex = np.eye(len(y_m)) - exog_m @ np.linalg.pinv(exog_m)
    yt_m = m_ex @ y_m
    xt_m = (m_ex @ endog_m)[:, 0]
    zt_m = m_ex @ z_m
    p_zt = zt_m @ np.linalg.pinv(zt_m)
    m_zt = np.eye(len(y_m)) - p_zt
    df1, df2 = z_m.shape[1], len(y_m) - exog_m.shape[1] - z_m.shape[1]
    f_crit = float(stats.f.ppf(0.95, df1, df2))
    for b_end in (ar_ci["lower"], ar_ci["upper"]):
        w_vec = yt_m - b_end * xt_m
        ar_f = ((w_vec @ p_zt @ w_vec) / df1) / ((w_vec @ m_zt @ w_vec) / df2)
        _assert_close(ar_f, f_crit, rtol=1e-9, atol=1e-9, label="mroz AR CI boundary")

    # Clustered, HAC, and WLS 2SLS
    rng = np.random.default_rng(77)
    cl_m = mr["age"].to_numpy(int) % 15
    w_m = rng.uniform(0.5, 2.5, size=len(mr))
    lm_cl = IV2SLS(y_m, exog_m, endog_m, z_m).fit(
        cov_type="clustered", clusters=cl_m, debiased=True
    )
    so_cl = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, vcov="clustered", clusters=cl_m, small_sample=True
    )
    _assert_close(so_cl.std_errors, lm_cl.std_errors.values, rtol=1e-11, atol=1e-11)

    lm_hac = IV2SLS(y_m, exog_m, endog_m, z_m).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=4, debiased=False
    )
    so_hac = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, vcov="hac", hac_lags=4, hac_kernel="bartlett", small_sample=False
    )
    _assert_close(so_hac.std_errors, lm_hac.std_errors.values, rtol=1e-11, atol=1e-11)

    lm_w = IV2SLS(y_m, exog_m, endog_m, z_m, weights=w_m).fit(cov_type="unadjusted", debiased=True)
    so_w = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, weights=w_m, vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_w.coefficients, lm_w.params.values, rtol=1e-11, atol=1e-11)
    _assert_close(so_w.std_errors, lm_w.std_errors.values, rtol=1e-11, atol=1e-11)

    # LIML (coefs & kappa vs linearmodels; standard asymptotic X'P_ZX bread SEs analytically)
    lm_liml = IVLIML(y_m, exog_m, endog_m, z_m).fit(cov_type="unadjusted", debiased=True)
    so_liml = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, estimator="liml", vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_liml.coefficients, lm_liml.params.values, rtol=1e-11, atol=1e-11)
    _assert_close(so_liml.kappa, lm_liml.kappa, rtol=1e-11, atol=1e-11)
    p_z = z_full @ np.linalg.pinv(z_full)
    u_liml = y_m - x_full @ so_liml.coefficients
    s2_liml = float(u_liml @ u_liml) / (len(y_m) - x_full.shape[1])
    se_liml_asymp = np.sqrt(np.diag(s2_liml * np.linalg.inv(x_full.T @ p_z @ x_full)))
    _assert_close(so_liml.std_errors, se_liml_asymp, rtol=1e-11, atol=1e-11)

    # 2-step IV-GMM vs linearmodels.IVGMM + exact Hansen J (both step-1 W and updated W)
    lm_gmm = IVGMM(y_m, exog_m, endog_m, z_m, weight_type="robust").fit(
        cov_type="robust", debiased=False
    )
    so_gmm = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, estimator="gmm", gmm_steps=2, vcov="hc0", small_sample=False
    )
    _assert_close(so_gmm.coefficients, lm_gmm.params.values, rtol=1e-11, atol=1e-11)
    _assert_close(so_gmm.std_errors, lm_gmm.std_errors.values, rtol=1e-11, atol=1e-11)
    _assert_close(so_gmm.gmm_objective, lm_gmm.j_stat.stat, rtol=1e-10, atol=1e-10)
    u_g2 = y_m - x_full @ so_gmm.coefficients
    g_u2 = z_full.T @ u_g2
    s_u2 = (z_full * u_g2[:, None]).T @ (z_full * u_g2[:, None])
    j_updated = float(g_u2 @ np.linalg.solve(s_u2, g_u2))
    _assert_close(
        so_gmm.diagnostics["overid_test"]["statistic"], j_updated, rtol=1e-10, atol=1e-10
    )

    # IV-CUE on well-scaled `mroz` covariates vs linearmodels.IVGMMCUE
    exog_s = np.column_stack(
        [
            np.ones(len(mr)),
            mr["exper"].to_numpy(float) / 10.0,
            mr["expersq"].to_numpy(float) / 100.0,
        ]
    )
    lm_cue = IVGMMCUE(y_m, exog_s, endog_m, z_m, weight_type="robust").fit(
        cov_type="robust", debiased=False
    )
    so_cue = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_s, estimator="cue", vcov="hc0", small_sample=False
    )
    _assert_close(so_cue.coefficients, lm_cue.params.values, rtol=1e-4, atol=1e-5)
    _assert_close(so_cue.std_errors, lm_cue.std_errors.values, rtol=1e-4, atol=1e-5)

    # Formula parity on `mroz` across Pandas, Polars, PyArrow
    mr_sub = mr[["lwage", "exper", "expersq", "educ", "fatheduc", "motheduc"]].reset_index(
        drop=True
    )
    f_iv = "lwage ~ exper + expersq | (educ ~ fatheduc + motheduc)"
    so_f_pd = so.panel.fit_iv_formula(f_iv, mr_sub, vcov="homoskedastic", small_sample=True)
    so_f_pl = so.panel.fit_iv_formula(
        f_iv, pl.from_pandas(mr_sub), vcov="homoskedastic", small_sample=True
    )
    so_f_pa = so.panel.fit_iv_formula(
        f_iv,
        pa.Table.from_pandas(mr_sub, preserve_index=False),
        vcov="homoskedastic",
        small_sample=True,
    )
    for fit in (so_f_pd, so_f_pl, so_f_pa):
        _assert_close(fit.coefficients, lm_2sls.params.values, rtol=1e-11, atol=1e-11)

    # 2. Wooldridge `card` dataset: HC1 + Driscoll-Kraay SEs + KP rk F
    cd = card.load().dropna(
        subset=["lwage", "exper", "expersq", "black", "south", "smsa", "educ", "nearc4", "nearc2"]
    )
    y_c = cd["lwage"].to_numpy(float)
    exog_c = np.column_stack(
        [np.ones(len(cd)), cd[["exper", "expersq", "black", "south", "smsa"]].to_numpy(float)]
    )
    endog_c = cd[["educ"]].to_numpy(float)
    z_c = cd[["nearc4", "nearc2"]].to_numpy(float)
    lm_cd = IV2SLS(y_c, exog_c, endog_c, z_c).fit(cov_type="robust", debiased=True)
    so_cd = so.panel.fit_iv(y_c, endog_c, z_c, exog_c, vcov="hc1", small_sample=True)
    _assert_close(so_cd.coefficients, lm_cd.params.values, rtol=1e-10, atol=1e-10)
    _assert_close(so_cd.std_errors, lm_cd.std_errors.values, rtol=1e-10, atol=1e-10)
    assert so_cd.diagnostics["kleibergen_paap_rk_f"] > 5.0
    assert so_cd.diagnostics["anderson_rubin_ci"] is not None

    # Driscoll-Kraay IV SEs on `card` grouped by age cohorts
    t_card = pd.factorize(cd["age"])[0]
    so_dk = so.panel.fit_iv(
        y_c, endog_c, z_c, exog_c, vcov="driscoll_kraay", time_ids=t_card, hac_lags=2
    )
    assert np.all(np.isfinite(so_dk.std_errors)) and np.all(so_dk.std_errors > 0.0)

    # 3. Multi-endogenous (K2=2) exact Cragg-Donald minimum-eigenvalue F & AR F + weak-IV unbounded CI
    n_m = 300
    ex2 = np.column_stack([np.ones(n_m), rng.normal(size=n_m)])
    z2 = rng.normal(size=(n_m, 3))
    eps2 = rng.normal(size=n_m)
    xe1 = 0.6 * z2[:, 0] + 0.4 * z2[:, 1] + 0.5 * eps2 + rng.normal(0.0, 0.7, size=n_m)
    xe2 = -0.3 * z2[:, 1] + 0.7 * z2[:, 2] - 0.4 * eps2 + rng.normal(0.0, 0.7, size=n_m)
    xe_mat = np.column_stack([xe1, xe2])
    y2 = 1.0 + 0.5 * ex2[:, 1] + 1.5 * xe1 - 0.8 * xe2 + eps2
    so_2e = so.panel.fit_iv(y2, xe_mat, z2, ex2, vcov="homoskedastic", small_sample=True)

    m_ex2 = np.eye(n_m) - ex2 @ np.linalg.pinv(ex2)
    xe_t = m_ex2 @ xe_mat
    z2_t = m_ex2 @ z2
    p_z2t = z2_t @ np.linalg.pinv(z2_t)
    m_z2t = np.eye(n_m) - p_z2t
    s_vv = (xe_t.T @ m_z2t @ xe_t) / (n_m - ex2.shape[1] - z2.shape[1])
    cd_exact = float(
        np.min(np.linalg.eigvals(np.linalg.solve(s_vv, xe_t.T @ p_z2t @ xe_t) / 3.0).real)
    )
    _assert_close(so_2e.diagnostics["cragg_donald_f"], cd_exact, rtol=1e-11, atol=1e-11)
    y2_t = m_ex2 @ y2
    ar_exact = ((y2_t @ p_z2t @ y2_t) / 3.0) / ((y2_t @ m_z2t @ y2_t) / (n_m - 5))
    _assert_close(
        so_2e.diagnostics["anderson_rubin_test"]["statistic"], ar_exact, rtol=1e-11, atol=1e-11
    )

    # Weak-IV regime: near-zero first stage triggers unbounded AR confidence set
    z_wk = rng.normal(size=(200, 1))
    e_wk = rng.normal(size=200)
    x_wk = (0.005 * z_wk[:, 0] + 0.8 * e_wk + rng.normal(size=200))[:, None]
    y_wk = 1.0 + 2.0 * x_wk[:, 0] + e_wk
    so_wk = so.panel.fit_iv(y_wk, x_wk, z_wk, np.ones((200, 1)))
    assert so_wk.diagnostics["cragg_donald_f"] < 3.84
    assert so_wk.diagnostics["anderson_rubin_ci_unbounded"] is True
    assert so_wk.diagnostics["anderson_rubin_ci"] is None


def test_iv_cue_mroz_unscaled_convergence() -> None:
    mr = mroz.load().dropna(subset=["lwage", "exper", "expersq", "educ", "fatheduc", "motheduc"])
    y_m = mr["lwage"].to_numpy(float)
    exog_m = np.column_stack([np.ones(len(mr)), mr[["exper", "expersq"]].to_numpy(float)])
    endog_m = mr[["educ"]].to_numpy(float)
    z_m = mr[["fatheduc", "motheduc"]].to_numpy(float)

    lm_cue = IVGMMCUE(y_m, exog_m, endog_m, z_m, weight_type="robust").fit(
        cov_type="robust", debiased=False
    )
    so_cue = so.panel.fit_iv(
        y_m, endog_m, z_m, exog_m, estimator="cue", vcov="hc0", small_sample=False
    )
    _assert_close(so_cue.coefficients, lm_cue.params.values, rtol=1e-4, atol=1e-4)
    _assert_close(so_cue.std_errors, lm_cue.std_errors.values, rtol=1e-4, atol=1e-4)


def test_sur_and_three_sls_grunfeld_debiased_iterated_mcelroy_bp_lm() -> None:
    # 1. Grunfeld 4-firm investment system: SUR & Iterated SUR with debiased_sigma=False/True
    gr = grunfeld.load_pandas().data
    firms = sorted(gr["firm"].unique())[:4]
    eqs_lm: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    eqs_so: list[tuple[str, np.ndarray, np.ndarray]] = []
    for firm in firms:
        sub = gr[gr["firm"] == firm].sort_values("year")
        yf = sub["invest"].to_numpy(float)
        xf = np.column_stack([np.ones(len(sub)), sub[["value", "capital"]].to_numpy(float)])
        eqs_lm[firm] = (yf, xf)
        eqs_so.append((firm, yf, xf))

    for deb in (False, True):
        lm_s = SUR(eqs_lm).fit(cov_type="unadjusted", debiased=deb)
        so_s = so.panel.fit_sur(eqs_so, iterated=False, debiased_sigma=deb)
        _assert_close(
            so_s["coefficients"], lm_s.params.values, rtol=1e-10, atol=1e-10, label=f"SUR deb={deb}"
        )
        _assert_close(
            np.sqrt(np.diag(so_s["vcov"])),
            lm_s.std_errors.values,
            rtol=1e-10,
            atol=1e-10,
            label=f"SUR SE deb={deb}",
        )

        # Exact analytical verification of McElroy (1977) R^2 and Breusch-Pagan LM test
        res_gls = np.column_stack([eq["residuals"] for eq in so_s["equations"]])
        t_obs = len(res_gls)
        denom_sig = float(t_obs - 3) if deb else float(t_obs)
        sig_gls = (res_gls.T @ res_gls) / denom_sig
        _assert_close(so_s["sigma"], sig_gls, rtol=1e-11, atol=1e-11, label=f"SUR sigma deb={deb}")

        sinv = np.linalg.inv(sig_gls)
        e_stack = np.concatenate([eq["residuals"] for eq in so_s["equations"]])
        y_dem = np.concatenate([y - y.mean() for _, y, _ in eqs_so])
        mcelroy_r2 = 1.0 - float(e_stack @ np.kron(sinv, np.eye(t_obs)) @ e_stack) / float(
            y_dem @ np.kron(sinv, np.eye(t_obs)) @ y_dem
        )
        _assert_close(so_s["system_r2"], mcelroy_r2, rtol=1e-11, atol=1e-11, label="McElroy R2")

        sd_vec = np.sqrt(np.diag(sig_gls))
        corr_mat = sig_gls / np.outer(sd_vec, sd_vec)
        bp_stat = float(
            t_obs
            * sum(corr_mat[i, j] ** 2 for i in range(len(firms)) for j in range(i + 1, len(firms)))
        )
        df_bp = len(firms) * (len(firms) - 1) // 2
        _assert_close(so_s["breusch_pagan_lm"]["statistic"], bp_stat, rtol=1e-11, atol=1e-11)
        assert so_s["breusch_pagan_lm"]["df"] == float(df_bp)
        _assert_close(
            so_s["breusch_pagan_lm"]["p_value"],
            float(stats.chi2.sf(bp_stat, df_bp)),
            rtol=1e-11,
            atol=1e-11,
        )

    # Iterated SUR on Grunfeld (tighten linearmodels default tol=1e-6 to 1e-12)
    lm_isur = SUR(eqs_lm).fit(
        cov_type="unadjusted", debiased=True, iterate=True, tol=1e-12, iter_limit=200
    )
    so_isur = so.panel.fit_sur(eqs_so, iterated=True, debiased_sigma=True, tol=1e-12, max_iter=200)
    _assert_close(so_isur["coefficients"], lm_isur.params.values, rtol=1e-10, atol=1e-10)
    _assert_close(
        np.sqrt(np.diag(so_isur["vcov"])), lm_isur.std_errors.values, rtol=1e-10, atol=1e-10
    )

    # 2. Klein-style simultaneous 2-equation system: Iterated 3SLS vs linearmodels.system.IV3SLS
    rng = np.random.default_rng(777)
    t_len = 150
    z_sys = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, 4))])
    errs = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.7], [0.7, 1.5]], size=t_len)
    e1 = 0.6 * z_sys[:, 1] + 0.5 * z_sys[:, 2] + 0.5 * errs[:, 0] + rng.normal(0.0, 0.5, size=t_len)
    e2 = 0.5 * z_sys[:, 3] - 0.6 * z_sys[:, 4] + 0.5 * errs[:, 1] + rng.normal(0.0, 0.5, size=t_len)
    y1 = 1.0 + 1.5 * z_sys[:, 1] + 2.0 * e1 + errs[:, 0]
    y2 = -0.5 + 0.9 * z_sys[:, 3] - 1.2 * e2 + errs[:, 1]

    for deb in (False, True):
        lm_i3 = IV3SLS(
            {
                "eq1": {
                    "dependent": y1,
                    "exog": z_sys[:, [0, 1]],
                    "endog": e1[:, None],
                    "instruments": z_sys[:, [2, 3, 4]],
                },
                "eq2": {
                    "dependent": y2,
                    "exog": z_sys[:, [0, 3]],
                    "endog": e2[:, None],
                    "instruments": z_sys[:, [1, 2, 4]],
                },
            }
        ).fit(cov_type="unadjusted", debiased=deb, iterate=True)
        so_i3 = so.panel.fit_three_sls(
            [
                ("eq1", y1, np.column_stack([z_sys[:, [0, 1]], e1])),
                ("eq2", y2, np.column_stack([z_sys[:, [0, 3]], e2])),
            ],
            z_sys,
            iterated=True,
            debiased_sigma=deb,
        )
        assert so_i3["converged"]
        _assert_close(so_i3["coefficients"], lm_i3.params.values, rtol=1e-7, atol=1e-7)
        _assert_close(
            np.sqrt(np.diag(so_i3["vcov"])), lm_i3.std_errors.values, rtol=1e-7, atol=1e-7
        )


def test_fama_macbeth_french_portfolios_shanken_grs_and_no_intercept() -> None:
    fr = french.load()
    port_cols = [c for c in fr.columns if c not in ("dates", "MktRF", "SMB", "HML", "Mom", "RF")][
        :10
    ]
    ret = fr[port_cols].to_numpy(float) - fr["RF"].to_numpy(float)[:, None]
    fac = fr[["MktRF", "SMB", "HML"]].to_numpy(float)
    t_len, n_assets = ret.shape
    k_fac = fac.shape[1]

    # 1. With intercept: Shanken SE vector, GRS F-stat & p-value, and linearmodels FM / NW parity
    so_sh = so.panel.fit_fama_macbeth(ret, fac, se_method="shanken", include_intercept=True)
    so_nw = so.panel.fit_fama_macbeth(
        ret, fac, se_method="newey_west", hac_lags=4, include_intercept=True
    )

    f1 = np.column_stack([np.ones(t_len), fac])
    coef_ts = np.linalg.lstsq(f1, ret, rcond=None)[0]
    alphas = coef_ts[0]
    betas = coef_ts[1:].T
    resid_ts = ret - f1 @ coef_ts
    sigma_e_unb = (resid_ts.T @ resid_ts) / (t_len - k_fac - 1)
    sigma_e_mle = (resid_ts.T @ resid_ts) / t_len
    f_bar = fac.mean(axis=0)
    sigma_f_mle = ((fac - f_bar).T @ (fac - f_bar)) / t_len
    sigma_f_unb = ((fac - f_bar).T @ (fac - f_bar)) / (t_len - 1)

    # Exact Shanken (1992) covariance: (1/T) * ((1 + c) P_B Sigma_e P_B' + blkdiag(0, Sigma_f))
    lam_f = so_sh["risk_premia"][1:]
    c_shanken = float(lam_f @ np.linalg.solve(sigma_f_unb, lam_f))
    b_aug = np.column_stack([np.ones(n_assets), betas])
    p_b = np.linalg.solve(b_aug.T @ b_aug, b_aug.T)
    sf_pad = np.zeros((1 + k_fac, 1 + k_fac))
    sf_pad[1:, 1:] = sigma_f_unb
    v_sh_exact = ((1.0 + c_shanken) * (p_b @ sigma_e_unb @ p_b.T) + sf_pad) / t_len
    _assert_close(so_sh["shanken_factor"], c_shanken, rtol=1e-12, atol=1e-12, label="Shanken c")
    _assert_close(so_sh["vcov_shanken"], v_sh_exact, rtol=1e-12, atol=1e-12, label="Shanken VCOV")
    _assert_close(
        so_sh["std_errors"],
        np.sqrt(np.diag(v_sh_exact)),
        rtol=1e-12,
        atol=1e-12,
        label="Shanken SE",
    )

    # Exact Gibbons-Ross-Shanken (1989) F-test
    grs_stat = (
        ((t_len - n_assets - k_fac) / n_assets)
        * float(alphas @ np.linalg.solve(sigma_e_mle, alphas))
        / (1.0 + float(f_bar @ np.linalg.solve(sigma_f_mle, f_bar)))
    )
    grs_pval = float(stats.f.sf(grs_stat, n_assets, t_len - n_assets - k_fac))
    _assert_close(so_sh["grs_test"]["statistic"], grs_stat, rtol=1e-11, atol=1e-11, label="GRS F")
    _assert_close(so_sh["grs_test"]["p_value"], grs_pval, rtol=1e-11, atol=1e-11, label="GRS p")

    # Cross-check against linearmodels.FamaMacBeth (both intercept=True and intercept=False)
    rows = [
        (i, t, ret[t, i], 1.0, betas[i, 0], betas[i, 1], betas[i, 2])
        for i in range(n_assets)
        for t in range(t_len)
    ]
    df_fm = pd.DataFrame(
        rows, columns=["asset", "time", "ret", "const", "b0", "b1", "b2"]
    ).set_index(["asset", "time"])
    lm_nw = LM_FamaMacBeth(df_fm["ret"], df_fm[["const", "b0", "b1", "b2"]]).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=4
    )
    _assert_close(so_nw["risk_premia"], lm_nw.params.values, rtol=1e-12, atol=1e-12)
    _assert_close(so_nw["std_errors"], lm_nw.std_errors.values, rtol=1e-12, atol=1e-12)

    so_no_int = so.panel.fit_fama_macbeth(
        ret, fac, se_method="fama_macbeth", include_intercept=False
    )
    lm_no_int = LM_FamaMacBeth(df_fm["ret"], df_fm[["b0", "b1", "b2"]]).fit(cov_type="unadjusted")
    _assert_close(so_no_int["risk_premia"], lm_no_int.params.values, rtol=1e-12, atol=1e-12)
    _assert_close(so_no_int["std_errors"], lm_no_int.std_errors.values, rtol=1e-12, atol=1e-12)


def test_dynamic_panel_gmm_exact_matrix_algebra_diff_sys_windmeijer_collapse_lags() -> None:
    rng = np.random.default_rng(101)
    n_ent, n_t = 40, 6
    rho, beta = 0.6, 1.2
    ent = np.repeat(np.arange(n_ent), n_t)
    tim = np.tile(np.arange(n_t), n_ent)
    y_mat = np.zeros((n_ent, n_t))
    x_mat = np.zeros((n_ent, n_t))
    for i in range(n_ent):
        ai = rng.normal(0.0, 1.0)
        y_mat[i, 0] = ai / (1.0 - rho) + rng.normal()
        x_mat[i, 0] = 0.3 * ai + rng.normal()
        for t in range(1, n_t):
            x_mat[i, t] = 0.3 * ai + rng.normal()
            y_mat[i, t] = ai + rho * y_mat[i, t - 1] + beta * x_mat[i, t] + rng.normal(0.0, 0.5)
    y_arr = y_mat.ravel()
    x_arr = x_mat.ravel()[:, None]

    # 1. Exact Arellano-Bond Difference GMM (1-step, 2-step naive, 2-step Windmeijer)
    ab1 = so.panel.fit_dynamic_panel_gmm(
        y_arr,
        ent,
        tim,
        x_exog=x_arr,
        method="difference",
        lags_y=1,
        two_step=False,
        windmeijer=False,
    )
    ab2_nw = so.panel.fit_dynamic_panel_gmm(
        y_arr,
        ent,
        tim,
        x_exog=x_arr,
        method="difference",
        lags_y=1,
        two_step=True,
        windmeijer=False,
    )
    ab2_w = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="difference", lags_y=1, two_step=True, windmeijer=True
    )

    t_d = n_t - 2
    n_gmm = sum(range(1, t_d + 1))
    n_z = n_gmm + 1
    h_diff = np.zeros((t_d, t_d))
    for r in range(t_d):
        h_diff[r, r] = 2.0
        if r > 0:
            h_diff[r, r - 1] = -1.0
        if r + 1 < t_d:
            h_diff[r, r + 1] = -1.0

    z_list, x_list, y_list = [], [], []
    for i in range(n_ent):
        zi = np.zeros((t_d, n_z))
        xi = np.zeros((t_d, 2))
        yi = np.zeros(t_d)
        col = 0
        for idx, t in enumerate(range(2, n_t)):
            yi[idx] = y_mat[i, t] - y_mat[i, t - 1]
            xi[idx, 0] = y_mat[i, t - 1] - y_mat[i, t - 2]
            xi[idx, 1] = x_mat[i, t] - x_mat[i, t - 1]
            for s in range(t - 1):
                zi[idx, col + s] = y_mat[i, s]
            col += t - 1
            zi[idx, n_gmm] = xi[idx, 1]
        z_list.append(zi)
        x_list.append(xi)
        y_list.append(yi)

    ztx = sum(z.T @ x for z, x in zip(z_list, x_list, strict=True))
    zty = sum(z.T @ y for z, y in zip(z_list, y_list, strict=True))
    w1 = np.linalg.pinv(sum(z.T @ h_diff @ z for z in z_list))
    a1 = ztx.T @ w1 @ ztx
    b1 = np.linalg.solve(a1, ztx.T @ w1 @ zty)
    e1 = [y - x @ b1 for x, y in zip(x_list, y_list, strict=True)]
    w2_inv = sum(np.outer(z.T @ e, z.T @ e) for z, e in zip(z_list, e1, strict=True))
    w2 = np.linalg.pinv(w2_inv)
    a2 = ztx.T @ w2 @ ztx
    b2 = np.linalg.solve(a2, ztx.T @ w2 @ zty)
    v2_naive = np.linalg.inv(a2)
    a1_inv = np.linalg.inv(a1)
    v1_rob = a1_inv @ (ztx.T @ w1 @ w2_inv @ w1 @ ztx) @ a1_inv

    e2 = [y - x @ b2 for x, y in zip(x_list, y_list, strict=True)]
    g2 = sum(z.T @ e for z, e in zip(z_list, e2, strict=True))
    d_mat = np.zeros((2, 2))
    for j in range(2):
        dw_inv_j = -sum(
            np.outer(z.T @ x[:, j], z.T @ e) + np.outer(z.T @ e, z.T @ x[:, j])
            for z, x, e in zip(z_list, x_list, e1, strict=True)
        )
        d_mat[:, j] = -v2_naive @ ztx.T @ w2 @ dw_inv_j @ w2 @ g2
    v_wind = v2_naive + d_mat @ v2_naive + v2_naive @ d_mat.T + d_mat @ v1_rob @ d_mat.T

    assert ab1["n_instruments"] == n_z
    _assert_close(ab1["coefficients"], b1, rtol=1e-12, atol=1e-12, label="AB 1-step b")
    _assert_close(ab1["vcov"], v1_rob, rtol=1e-12, atol=1e-12, label="AB 1-step VCOV")
    _assert_close(ab2_nw["coefficients"], b2, rtol=1e-12, atol=1e-12, label="AB 2-step b")
    _assert_close(ab2_nw["vcov"], v2_naive, rtol=1e-12, atol=1e-12, label="AB 2-step naive VCOV")
    assert ab2_w["windmeijer_applied"] is True
    _assert_close(ab2_w["vcov"], v_wind, rtol=1e-12, atol=1e-12, label="Windmeijer VCOV")

    # 2. Exact Blundell-Bond System GMM (1-step & 2-step) matrix algebra
    sys1 = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="system", lags_y=1, two_step=False, windmeijer=False
    )
    sys2 = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="system", lags_y=1, two_step=True, windmeijer=True
    )
    h_sys = np.block([[h_diff, np.zeros((t_d, t_d))], [np.zeros((t_d, t_d)), np.eye(t_d)]])
    n_zs = n_gmm + t_d + 2
    zs_l, xs_l, ys_l = [], [], []
    for i in range(n_ent):
        zi = np.zeros((2 * t_d, n_zs))
        xi = np.zeros((2 * t_d, 3))
        yi = np.zeros(2 * t_d)
        col = 0
        for idx, t in enumerate(range(2, n_t)):
            yi[idx] = y_mat[i, t] - y_mat[i, t - 1]
            xi[idx, 0] = y_mat[i, t - 1] - y_mat[i, t - 2]
            xi[idx, 1] = x_mat[i, t] - x_mat[i, t - 1]
            for s in range(t - 1):
                zi[idx, col + s] = y_mat[i, s]
            col += t - 1
            zi[idx, n_gmm + t_d] = xi[idx, 1]
            l_row = t_d + idx
            yi[l_row] = y_mat[i, t]
            xi[l_row, 0] = y_mat[i, t - 1]
            xi[l_row, 1] = x_mat[i, t]
            xi[l_row, 2] = 1.0
            zi[l_row, n_gmm + idx] = y_mat[i, t - 1] - y_mat[i, t - 2]
            zi[l_row, n_gmm + t_d] = x_mat[i, t]
            zi[l_row, n_gmm + t_d + 1] = 1.0
        zs_l.append(zi)
        xs_l.append(xi)
        ys_l.append(yi)
    ztx_s = sum(z.T @ x for z, x in zip(zs_l, xs_l, strict=True))
    zty_s = sum(z.T @ y for z, y in zip(zs_l, ys_l, strict=True))
    w1_s = np.linalg.pinv(sum(z.T @ h_sys @ z for z in zs_l))
    b1_s = np.linalg.solve(ztx_s.T @ w1_s @ ztx_s, ztx_s.T @ w1_s @ zty_s)
    e1_s = [y - x @ b1_s for x, y in zip(xs_l, ys_l, strict=True)]
    w2_s = np.linalg.pinv(sum(np.outer(z.T @ e, z.T @ e) for z, e in zip(zs_l, e1_s, strict=True)))
    b2_s = np.linalg.solve(ztx_s.T @ w2_s @ ztx_s, ztx_s.T @ w2_s @ zty_s)
    assert sys1["n_instruments"] == n_zs
    _assert_close(sys1["coefficients"], b1_s, rtol=1e-12, atol=1e-12, label="BB 1-step b")
    _assert_close(sys2["coefficients"], b2_s, rtol=1e-12, atol=1e-12, label="BB 2-step b")

    # 3. Instrument reduction options (`collapse=True`, `max_iv_lags=2`) and `lags_y=2`
    ab_col = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="difference", collapse=True
    )
    ab_cap = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="difference", max_iv_lags=2
    )
    ab_p2 = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent, tim, x_exog=x_arr, method="difference", lags_y=2
    )
    assert ab_col["n_instruments"] == t_d + 1
    assert ab_cap["n_instruments"] == (1 + 2 + 2 + 2) + 1
    assert len(ab_p2["coefficients"]) == 3
    assert np.all(np.isfinite(ab_p2["std_errors"]))


def test_staggered_did_cs_sun_abraham_borusyak_event_study_and_honest_did_lp() -> None:
    rng = np.random.default_rng(2026)
    n_u, n_t = 60, 6
    cohorts = [None] * 20 + [3] * 20 + [4] * 20
    alpha_u = rng.normal(0.0, 1.0, size=n_u)
    gamma_t = np.linspace(0.0, 1.5, n_t)
    u_l, t_l, ft_l, y_l = [], [], [], []
    for i in range(n_u):
        g = cohorts[i]
        for t in range(n_t):
            eff = (2.0 + 0.5 * (t - g)) if (g is not None and t >= g) else 0.0
            y_l.append(alpha_u[i] + gamma_t[t] + eff + rng.normal(0.0, 0.3))
            u_l.append(i)
            t_l.append(t)
            ft_l.append(g)
    y_d = np.asarray(y_l, dtype=float)
    u_d = np.asarray(u_l, dtype=int)
    t_d = np.asarray(t_l, dtype=int)
    g_arr = np.array([-1 if g is None else g for g in ft_l])
    y_mat = y_d.reshape(n_u, n_t)

    # 1. Callaway-Sant'Anna: `not_yet_treated`, `base_period_universal=False|True`,
    #    exact aggregations (simple/dynamic/group/calendar) & uniform CI bands
    for bpu in (False, True):
        cs = so.panel.fit_callaway_santanna(
            y_d,
            u_d,
            t_d,
            ft_l,
            control_group="not_yet_treated",
            method="doubly_robust",
            base_period_universal=bpu,
            n_boot=300,
            seed=42,
        )
        z_crit = float(stats.norm.ppf(0.975))
        assert cs["crit_val"] >= z_crit - 1e-6
        for c in cs["cells"]:
            g, t, base = c["group"], c["time"], c["base_period"]
            assert base == (g - 1 if (bpu or t >= g) else t - 1)
            dy = y_mat[:, t] - y_mat[:, base]
            tr = np.array([coh == g for coh in cohorts])
            ctrl = np.array([coh is None or coh > max(t, g) for coh in cohorts])
            _assert_close(c["att"], float(dy[tr].mean() - dy[ctrl].mean()), rtol=1e-12, atol=1e-12)
            assert c["uniform_ci"]["lower"] <= c["pointwise_ci"]["lower"] + 1e-10
            assert c["uniform_ci"]["upper"] >= c["pointwise_ci"]["upper"] - 1e-10

        # Equal cohort sizes (20 each) -> exact analytical dynamic/group/calendar means
        post_cells = [c for c in cs["cells"] if c["event_time"] >= 0]
        _assert_close(
            cs["aggregations"]["simple"]["overall_att"],
            float(np.mean([c["att"] for c in post_cells])),
            rtol=1e-12,
            atol=1e-12,
        )
        for agg_key, group_fn in [
            ("dynamic", lambda c: c["event_time"]),
            ("group", lambda c: c["group"]),
            ("calendar", lambda c: c["time"]),
        ]:
            agg = cs["aggregations"][agg_key]
            assert agg["crit_val"] >= z_crit - 1e-6
            for entry in agg["entries"]:
                k_val = entry["key"]
                src = cs["cells"] if agg_key == "dynamic" else post_cells
                matched = [c["att"] for c in src if group_fn(c) == k_val]
                _assert_close(entry["att"], float(np.mean(matched)), rtol=1e-12, atol=1e-12)

    # 2. Sun-Abraham exact parity against cohort-interacted TWFE OLS
    sa = so.panel.fit_sun_abraham(y_d, u_d, t_d, ft_l, ref_period=-1, cluster_by_unit=True)
    inter_cols, inter_keys = [], []
    for g in (3, 4):
        for e in sorted({t - g for t in range(n_t) if t - g != -1}):
            inter_cols.append(((g_arr == g) & (t_d - g == e)).astype(float))
            inter_keys.append((g, e))
    fe_sa = so.panel.fit_fe_ols(
        y_d, np.column_stack(inter_cols), [u_d, t_d], vcov="clustered", clusters=u_d
    )
    b_int, v_int = fe_sa.coefficients, fe_sa.vcov()
    for est in sa["estimates"]:
        e = est["event_time"]
        idxs = [i for i, (_, ev) in enumerate(inter_keys) if ev == e]
        w_e = np.array(
            [np.sum((g_arr == inter_keys[i][0]) & (t_d - inter_keys[i][0] == e)) for i in idxs],
            dtype=float,
        )
        w_e /= w_e.sum()
        _assert_close(est["estimate"], float(w_e @ b_int[idxs]), rtol=1e-11, atol=1e-11)
        _assert_close(
            est["std_error"],
            float(np.sqrt(w_e @ v_int[np.ix_(idxs, idxs)] @ w_e)),
            rtol=1e-11,
            atol=1e-11,
        )

    # 3. Borusyak-Jaravel-Spiess (2024) exact imputation + exact Theorem-3 conservative SEs
    bj = so.panel.fit_borusyak_imputation(y_d, u_d, t_d, ft_l)
    untreated = np.array([g is None or t < g for g, t in zip(ft_l, t_l, strict=True)])
    d_full = np.hstack([np.eye(n_u)[u_d], np.eye(n_t)[t_d][:, 1:]])
    d0 = d_full[untreated]
    d1 = d_full[~untreated]
    fe_hat = np.linalg.lstsq(d0, y_d[untreated], rcond=None)[0]
    eps0 = y_d[untreated] - d0 @ fe_hat
    tau1 = y_d[~untreated] - d1 @ fe_hat
    _assert_close(bj["overall_att"], float(tau1.mean()), rtol=1e-11, atol=1e-11)

    # BJS conservative treated residuals: tau_hat - mean_{g,t}(tau_hat)
    tr_g = g_arr[~untreated]
    tr_t = t_d[~untreated]
    tr_u = u_d[~untreated]
    un_u = u_d[untreated]
    eps1_cons = np.array(
        [tau1[k] - tau1[(tr_g == tr_g[k]) & (tr_t == tr_t[k])].mean() for k in range(len(tau1))]
    )

    def _bjs_se(w1: np.ndarray) -> float:
        # Imputation weights v_0 = -D_0 (D_0' D_0)^+ D_1' w_1
        v0 = -d0 @ np.linalg.lstsq(d0.T @ d0, d1.T @ w1, rcond=None)[0]
        scores = np.zeros(n_u)
        np.add.at(scores, tr_u, w1 * eps1_cons)
        np.add.at(scores, un_u, v0 * eps0)
        return float(np.sqrt(np.sum(scores**2)))

    w_all = np.full(len(tau1), 1.0 / len(tau1))
    _assert_close(bj["overall_se"], _bjs_se(w_all), rtol=1e-8, atol=1e-8, label="BJS overall SE")
    for est in bj["dynamic_estimates"]:
        h = est["event_time"]
        mask_h = (tr_t - tr_g) == h
        _assert_close(est["estimate"], float(tau1[mask_h].mean()), rtol=1e-11, atol=1e-11)
        w_h = np.where(mask_h, 1.0 / mask_h.sum(), 0.0)
        _assert_close(est["std_error"], _bjs_se(w_h), rtol=1e-8, atol=1e-8, label=f"BJS SE e={h}")

    # 4. Event study with min_event/max_event binning, cluster_by_unit=False, & joint pre-trend F
    es_bin = so.panel.fit_event_study(
        y_d, u_d, t_d, ft_l, ref_period=-1, min_event=-2, max_event=1, cluster_by_unit=False
    )
    rel = np.where(g_arr >= 0, np.clip(t_d - g_arr, -2, 1), -999)
    x_es = np.column_stack([((g_arr >= 0) & (rel == e)).astype(float) for e in (-2, 0, 1)])
    ols_es = sm.OLS(y_d, np.hstack([x_es, d_full])).fit()
    ols_hc1 = ols_es.get_robustcov_results(cov_type="HC1")
    _assert_close(
        [e["estimate"] for e in es_bin["estimates"]], ols_es.params[:3], rtol=1e-11, atol=1e-11
    )
    _assert_close(
        [e["std_error"] for e in es_bin["estimates"]], ols_hc1.bse[:3], rtol=1e-11, atol=1e-11
    )
    # Pre-trend Wald F test on e=-2 (1 pre-period -> F = t^2)
    t_pre = es_bin["estimates"][0]["estimate"] / es_bin["estimates"][0]["std_error"]
    _assert_close(es_bin["pretrend_test"]["statistic"], t_pre**2, rtol=1e-11, atol=1e-11)

    # 5. HonestDiD LP exact verification against `scipy.optimize.linprog` (RM & SD, multi-horizon)
    es_full = so.panel.fit_event_study(y_d, u_d, t_d, ft_l, ref_period=-1)
    beta_h = np.array([e["estimate"] for e in es_full["estimates"]])
    v_h = es_full["vcov"]
    n_pre = es_full["n_pre"]
    n_post = len(beta_h) - n_pre
    l_vec = np.array([0.6, 0.4, 0.0][:n_post])

    # Smoothness Delta^{SD}(M = 0.2) LP
    m_sd = 0.2
    hd_sm = so.panel.honest_did_sensitivity(beta_h, v_h, n_pre, l_vec, method="smoothness", m=m_sd)
    n_tot = n_pre + 1 + n_post
    a_sd, b_sd = [], []
    for idx in range(1, n_tot - 1):
        for sgn in (1.0, -1.0):
            row = np.zeros(n_post)
            const = 0.0
            for pos, coef in ((idx + 1, 1.0), (idx, -2.0), (idx - 1, 1.0)):
                if pos < n_pre:
                    const += sgn * coef * beta_h[pos]
                elif pos > n_pre:
                    row[pos - (n_pre + 1)] += sgn * coef
            if np.any(row != 0.0):
                a_sd.append(row)
                b_sd.append(m_sd - const)
    lp_min = optimize.linprog(l_vec, A_ub=a_sd, b_ub=b_sd, bounds=(None, None), method="highs")
    lp_max = optimize.linprog(-l_vec, A_ub=a_sd, b_ub=b_sd, bounds=(None, None), method="highs")
    pt = float(l_vec @ beta_h[n_pre:])
    _assert_close(hd_sm["identified_set_lower"], pt + float(lp_max.fun), rtol=1e-9, atol=1e-9)
    _assert_close(hd_sm["identified_set_upper"], pt - float(lp_min.fun), rtol=1e-9, atol=1e-9)

    # Relative magnitudes Delta^{RM}(M_bar = 1.5) LP
    m_bar = 1.5
    hd_rm = so.panel.honest_did_sensitivity(
        beta_h, v_h, n_pre, l_vec, method="relative_magnitudes", m_bar=m_bar
    )
    max_pre_diff = float(np.max(np.abs(np.diff(np.append(beta_h[:n_pre], 0.0)))))
    bound_rm = m_bar * max_pre_diff
    a_rm, b_rm = [], []
    for k in range(n_post):
        for sgn in (1.0, -1.0):
            row = np.zeros(n_post)
            row[k] = sgn
            if k > 0:
                row[k - 1] = -sgn
            a_rm.append(row)
            b_rm.append(bound_rm)
    lp_rm_min = optimize.linprog(l_vec, A_ub=a_rm, b_ub=b_rm, bounds=(None, None), method="highs")
    lp_rm_max = optimize.linprog(-l_vec, A_ub=a_rm, b_ub=b_rm, bounds=(None, None), method="highs")
    _assert_close(hd_rm["identified_set_lower"], pt + float(lp_rm_max.fun), rtol=1e-9, atol=1e-9)
    _assert_close(hd_rm["identified_set_upper"], pt - float(lp_rm_min.fun), rtol=1e-9, atol=1e-9)


def test_synthetic_control_sdid_ascm_and_rdd_exact_analytical_oracles() -> None:
    rng = np.random.default_rng(2026)
    n_units, t_total, t_treat = 12, 16, 10
    donors = rng.normal(size=(n_units - 1, t_total)) + np.linspace(0.0, 2.0, t_total)[None, :]
    w_true = np.zeros(n_units - 1)
    w_true[:3] = [0.5, 0.3, 0.2]
    y_tr = w_true @ donors
    y_tr[t_treat:] += 3.0
    y_panel = np.vstack([y_tr[None, :], donors])

    # 1. Synthetic Control with covariates, custom feature_weights, and exact placebo p-value
    cov_donors = rng.normal(size=(n_units - 1, 2))
    cov_mat = np.vstack([(w_true @ cov_donors)[None, :], cov_donors])
    fw = np.array([1.0] * t_treat + [2.0, 2.0])
    scm = so.panel.fit_synthetic_control(
        y_panel,
        treated_unit=0,
        treat_time=t_treat,
        covariates=cov_mat,
        feature_weights=fw,
        run_placebo=True,
    )
    _assert_close(scm["weights"], w_true, rtol=1e-4, atol=1e-4, label="SCM cov weights")
    _assert_close(scm["att"], 3.0, rtol=1e-4, atol=1e-4, label="SCM cov ATT")
    assert len(scm["placebo_ratios"]) == n_units
    p_exact = float(np.mean(scm["placebo_ratios"] >= scm["rmspe_ratio"] - 1e-12))
    _assert_close(scm["placebo_p_value"], p_exact, rtol=1e-12, atol=1e-12, label="SCM placebo p")

    # 2. Synthetic DiD: placebo, bootstrap, and exact leave-one-unit-out jackknife variance
    y_tr2 = w_true @ donors + 1.5
    y_tr2[t_treat:] += 2.5
    y_tr3 = w_true @ donors - 0.8
    y_tr3[t_treat:] += 3.5
    y_sd = np.vstack([y_tr[None, :], y_tr2[None, :], y_tr3[None, :], donors])
    sd_pl = so.panel.fit_synthetic_did(
        y_sd, treated_units=[0, 1, 2], treat_time=t_treat, se_method="placebo", n_reps=80, seed=42
    )
    sd_jk = so.panel.fit_synthetic_did(
        y_sd, treated_units=[0, 1, 2], treat_time=t_treat, se_method="jackknife", seed=42
    )
    sd_bt1 = so.panel.fit_synthetic_did(
        y_sd, treated_units=[0, 1, 2], treat_time=t_treat, se_method="bootstrap", n_reps=80, seed=42
    )
    sd_bt2 = so.panel.fit_synthetic_did(
        y_sd, treated_units=[0, 1, 2], treat_time=t_treat, se_method="bootstrap", n_reps=80, seed=42
    )
    assert sd_pl["std_error"] > 0.0 and sd_bt1["std_error"] > 0.0
    _assert_close(sd_bt1["std_error"], sd_bt2["std_error"], rtol=0.0, atol=0.0)

    n_sd = y_sd.shape[0]
    taus_loo = []
    for drop_i in range(n_sd):
        y_sub = np.delete(y_sd, drop_i, axis=0)
        tr_sub = [u if u < drop_i else u - 1 for u in (0, 1, 2) if u != drop_i]
        fit_sub = so.panel.fit_synthetic_did(
            y_sub, treated_units=tr_sub, treat_time=t_treat, se_method="placebo", n_reps=2, seed=1
        )
        taus_loo.append(fit_sub["att"])
    taus_arr = np.asarray(taus_loo)
    se_jk_exact = float(np.sqrt(((n_sd - 1.0) / n_sd) * np.sum((taus_arr - taus_arr.mean()) ** 2)))
    _assert_close(sd_jk["std_error"], se_jk_exact, rtol=1e-11, atol=1e-11, label="SDID jackknife")

    # 3. Ridge-Augmented Synthetic Control: exact centered Ridge formula + auto LOO-CV lam=None
    y_noisy = y_panel.copy()
    y_noisy[0, :t_treat] += rng.normal(0.0, 0.3, size=t_treat)
    lam_val = 1.5
    ascm = so.panel.fit_augmented_synth(y_noisy, treated_unit=0, treat_time=t_treat, lam=lam_val)
    x0 = y_noisy[1:, :t_treat]
    x1 = y_noisy[0, :t_treat]
    x0_mean = x0.mean(axis=0, keepdims=True)
    x0_c = x0 - x0_mean
    x1_c = x1 - x0_mean[0]
    w_scm = ascm["scm_weights"]
    w_ascm_exact = w_scm + x0_c @ np.linalg.solve(
        x0_c.T @ x0_c + lam_val * np.eye(t_treat), x1_c - x0_c.T @ w_scm
    )
    _assert_close(ascm["ascm_weights"], w_ascm_exact, rtol=1e-12, atol=1e-12, label="ASCM weights")
    assert ascm["l2_imbalance_ascm"] <= ascm["l2_imbalance_scm"] + 1e-12

    ascm_cv = so.panel.fit_augmented_synth(y_noisy, treated_unit=0, treat_time=t_treat, lam=None)
    assert ascm_cv["lambda"] > 0.0 and np.isfinite(ascm_cv["att"])
    assert ascm_cv["l2_imbalance_ascm"] <= ascm_cv["l2_imbalance_scm"] + 1e-10

    # 4. Sharp RDD across ALL 3 kernels (`triangular`, `epanechnikov`, `uniform`) x `poly_order=1, 2`
    #    exact local-polynomial WLS, CCT bias-corrected point estimate, and CCT NN robust SEs
    n_rdd = 600
    r_var = rng.uniform(-1.0, 1.0, size=n_rdd)
    y_rdd = (
        1.0
        + 0.8 * r_var
        + 0.6 * r_var**2
        - 0.3 * r_var**3
        + 2.5 * (r_var >= 0.0)
        + rng.normal(0.0, 0.3, size=n_rdd)
    )

    def _kern(u: np.ndarray, name: str) -> np.ndarray:
        au = np.abs(u)
        if name == "triangular":
            return np.where(au < 1.0, 1.0 - au, 0.0)
        if name == "epanechnikov":
            return np.where(au < 1.0, 0.75 * (1.0 - au**2), 0.0)
        return np.where(au <= 1.0, 0.5, 0.0)

    def _nn_sigma2(r_s: np.ndarray, y_s: np.ndarray, j_nn: int) -> np.ndarray:
        n_s = len(r_s)
        order = np.argsort(r_s)
        r_o, y_o = r_s[order], y_s[order]
        s2_o = np.zeros(n_s)
        for i in range(n_s):
            dists = np.abs(r_o - r_o[i])
            dists[i] = np.inf
            nn_idx = np.argpartition(dists, j_nn)[:j_nn]
            s2_o[i] = (j_nn / (j_nn + 1.0)) * (y_o[i] - y_o[nn_idx].mean()) ** 2
        out = np.zeros(n_s)
        out[order] = s2_o
        return out

    h_bw, b_bw, j_nn = 0.45, 0.65, 3
    for kern in ("triangular", "epanechnikov", "uniform"):
        for p_ord in (1, 2):
            fit = so.panel.fit_rdd(
                y_rdd,
                r_var,
                cutoff=0.0,
                kernel=kern,
                poly_order=p_ord,
                bias_poly_order=p_ord + 1,
                bandwidth=h_bw,
                bias_bandwidth=b_bw,
                nn_matches=j_nn,
            )

            def _side_cct(
                yv: np.ndarray, rv: np.ndarray, k_name: str = kern, deg: int = p_ord
            ) -> tuple[float, float, float, float]:
                wh = _kern(rv / h_bw, k_name)
                wb = _kern(rv / b_bw, k_name)
                mh, mb = wh > 0.0, wb > 0.0
                xh = np.column_stack([rv[mh] ** k for k in range(deg + 1)])
                xb = np.column_stack([rv[mb] ** k for k in range(deg + 2)])
                gh = (xh * wh[mh, None]).T @ xh
                gb = (xb * wb[mb, None]).T @ xb
                bh = np.linalg.solve(gh, (xh * wh[mh, None]).T @ yv[mh])
                bq = np.linalg.solve(gb, (xb * wb[mb, None]).T @ yv[mb])
                c_p = float(np.linalg.solve(gh, (xh * wh[mh, None]).T @ (rv[mh] ** (deg + 1)))[0])
                l_conv = np.zeros(len(yv))
                l_conv[mh] = np.linalg.solve(gh, (xh * wh[mh, None]).T)[0]
                l_bias = np.zeros(len(yv))
                l_bias[mb] = np.linalg.solve(gb, (xb * wb[mb, None]).T)[deg + 1]
                s2 = _nn_sigma2(rv, yv, j_nn)
                return (
                    float(bh[0]),
                    float(bh[0] - c_p * bq[deg + 1]),
                    float(np.sum((l_conv**2) * s2)),
                    float(np.sum(((l_conv - c_p * l_bias) ** 2) * s2)),
                )

            m_r, bc_r, vc_r, vr_r = _side_cct(y_rdd[r_var >= 0.0], r_var[r_var >= 0.0])
            m_l, bc_l, vc_l, vr_l = _side_cct(y_rdd[r_var < 0.0], r_var[r_var < 0.0])
            lbl = f"RDD({kern}, p={p_ord})"
            _assert_close(fit["tau_conventional"], m_r - m_l, rtol=1e-11, atol=1e-11, label=lbl)
            _assert_close(fit["tau_bias_corrected"], bc_r - bc_l, rtol=1e-11, atol=1e-11, label=lbl)
            _assert_close(
                fit["se_conventional"], np.sqrt(vc_r + vc_l), rtol=1e-11, atol=1e-11, label=lbl
            )
            _assert_close(fit["se_robust"], np.sqrt(vr_r + vr_l), rtol=1e-11, atol=1e-11, label=lbl)

    # Auto MSE-optimal bandwidth (`bandwidth=None`) + CJM density test
    rdd_auto = so.panel.fit_rdd(
        y_rdd, r_var, cutoff=0.0, kernel="epanechnikov", poly_order=1, bandwidth=None
    )
    assert rdd_auto["bandwidth"] > 0.0 and rdd_auto["bias_bandwidth"] > 0.0
    assert abs(rdd_auto["tau_bias_corrected"] - 2.5) < 0.25

    dens_ok = so.panel.rdd_density_test(r_var, cutoff=0.0)
    assert dens_ok["p_value"] > 0.05 and abs(dens_ok["density_left"] - 0.5) < 0.15


# ============================================================================
# Part B: `so-tsa` Ecosystem Absorption (`statsmodels.tsa`, `arch`, `scipy`,
#         classic datasets, and live R `stats` / `datasets`)
# ============================================================================


def test_unit_root_cointegration_auto_lags_zivot_andrews_and_ljung_box_df() -> None:
    md = macrodata.load_pandas().data
    y_gdp = np.log(md["realgdp"].to_numpy(float))
    y_cons = np.log(md["realcons"].to_numpy(float))
    sun = sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float)
    y_cpi = np.log(core_cpi.load()["CPILFESL"].to_numpy(float))[:300]

    # 1. ADF auto lag selection (`aic`, `bic`, `tstat`) where rules diverge on `core_cpi`
    for rule, sm_rule, ar_rule in [
        ("aic", "AIC", "AIC"),
        ("bic", "BIC", "BIC"),
        ("tstat", "t-stat", "t-stat"),
    ]:
        adf_so = so.tsa.adf_test(y_cpi, trend="c", lag_rule=rule, max_lags=12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_sm = stattools.adfuller(y_cpi, maxlag=12, regression="c", autolag=sm_rule)
        adf_ar = ADF(y_cpi, trend="c", max_lags=12, method=ar_rule)
        assert adf_so["used_lags"] == adf_sm[2] == adf_ar.lags
        _assert_close(adf_so["statistic"], adf_sm[0], rtol=1e-11, atol=1e-11, label=f"ADF {rule}")
        _assert_close(adf_so["statistic"], adf_ar.stat, rtol=1e-11, atol=1e-11)

    # 2. DF-GLS auto lag selection on `macrodata` (`aic`/`bic`/`tstat`) & fixed lags on `core_cpi`
    for rule, ar_rule in [("aic", "AIC"), ("bic", "BIC"), ("tstat", "t-stat")]:
        dg_so = so.tsa.df_gls_test(y_gdp, trend="ct", lag_rule=rule, max_lags=8)
        dg_ar = DFGLS(y_gdp, trend="ct", max_lags=8, method=ar_rule)
        assert dg_so["used_lags"] == dg_ar.lags
        _assert_close(dg_so["statistic"], dg_ar.stat, rtol=1e-11, atol=1e-11, label=f"DFGLS {rule}")
    for k_lag in (0, 3, 6, 11):
        _assert_close(
            so.tsa.df_gls_test(y_cpi, trend="c", lags=k_lag)["statistic"],
            DFGLS(y_cpi, trend="c", lags=k_lag).stat,
            rtol=1e-11,
            atol=1e-11,
        )

    # 3. Engle-Granger auto lag selection (`aic`, `bic`, `tstat`) on `macrodata` (realcons, realgdp)
    for rule, sm_rule, ar_rule in [
        ("aic", "aic", "aic"),
        ("bic", "bic", "bic"),
        ("tstat", "t-stat", "t-stat"),
    ]:
        eg_so = so.tsa.engle_granger_test(
            y_cons, y_gdp[:, None], trend="c", lag_rule=rule, max_lags=6
        )
        eg_sm = stattools.coint(y_cons, y_gdp, trend="c", maxlag=6, autolag=sm_rule)
        eg_ar = engle_granger(y_cons, y_gdp, trend="c", max_lags=6, method=ar_rule)
        assert eg_so["used_lags"] == eg_ar.lags
        _assert_close(eg_so["statistic"], eg_sm[0], rtol=1e-11, atol=1e-11, label=f"EG {rule}")
        _assert_close(eg_so["statistic"], eg_ar.stat, rtol=1e-11, atol=1e-11)

    # 4. Zivot-Andrews (`c`, `t`, `ct`) vs live `arch.unitroot.ZivotAndrews`
    rng = np.random.default_rng(77)
    y_brk = np.zeros(200)
    for t in range(1, 200):
        tr_brk = 0.15 * max(0.0, t - 100.0)
        y_brk[t] = 0.5 * y_brk[t - 1] + 0.5 * (0.05 * t + tr_brk) + rng.normal(0.0, 0.5)
    for bk in ("c", "t", "ct"):
        za_so = so.tsa.zivot_andrews_test(y_brk, break_kind=bk, lags=1, trim=0.15)
        za_ar = ZivotAndrews(y_brk, lags=1, trim=0.15, trend=bk)
        _assert_close(za_so["statistic"], za_ar.stat, rtol=1e-11, atol=1e-11, label=f"ZA({bk})")
    for bk in ("c", "ct"):
        za_md_so = so.tsa.zivot_andrews_test(
            y_gdp, break_kind=bk, lag_rule="aic", max_lags=6, trim=0.15
        )
        za_md_ar = ZivotAndrews(y_gdp, max_lags=6, trim=0.15, trend=bk, method="aic")
        assert za_md_so["used_lags"] == za_md_ar.lags
        _assert_close(za_md_so["statistic"], za_md_ar.stat, rtol=1e-9, atol=1e-9)

    # 5. Ljung-Box with `model_df > 0` vs `statsmodels` and live R `stats::Box.test(..., fitdf=...)`
    for mdf in (1, 2, 4):
        lb_so = so.tsa.ljung_box_test(sun, lags=12, model_df=mdf)
        lb_sm = acorr_ljungbox(sun, lags=[12], model_df=mdf)
        _assert_close(lb_so["statistic"], lb_sm["lb_stat"].iloc[0], rtol=1e-11, atol=1e-11)
        _assert_close(lb_so["p_value"], lb_sm["lb_pvalue"].iloc[0], rtol=1e-11, atol=1e-11)
    if HAS_RSCRIPT:
        r_lb = _run_r_json(
            f"""
            x <- {_r_vec(sun)}
            bt <- Box.test(x, lag = 12, type = "Ljung-Box", fitdf = 3)
            cat(sprintf('{{"stat":%.17g,"pval":%.17g}}', bt$statistic, bt$p.value))
            """
        )
        lb_so3 = so.tsa.ljung_box_test(sun, lags=12, model_df=3)
        _assert_close(lb_so3["statistic"], r_lb["stat"], rtol=1e-11, atol=1e-11)
        _assert_close(lb_so3["p_value"], r_lb["pval"], rtol=1e-11, atol=1e-11)


def test_stl_robust_outliers_cf_filter_nodrift_and_mstl() -> None:
    # 1. STL(robust=True) with injected outliers vs statsmodels.STL(robust=True) & R stats::stl
    rng = np.random.default_rng(77)
    t_idx = np.arange(144, dtype=float)
    y_clean = (
        50.0
        + 0.12 * t_idx
        + 4.0 * np.sin(2.0 * np.pi * t_idx / 12.0)
        + rng.normal(0.0, 0.25, size=144)
    )
    y_out = y_clean.copy()
    outlier_idxs = [25, 70, 115]
    y_out[25] += 30.0
    y_out[70] -= 35.0
    y_out[115] += 28.0

    stl_so = so.tsa.stl_decompose(y_out, period=12, seasonal=7, robust=True)
    stl_sm = STL(y_out, period=12, seasonal=7, robust=True).fit()
    _assert_close(stl_so["weights"][outlier_idxs], np.zeros(3), rtol=0.0, atol=1e-12)
    _assert_close(stl_so["trend"], stl_sm.trend, rtol=1e-6, atol=1e-5, label="STL robust trend")
    _assert_close(
        stl_so["seasonal"], stl_sm.seasonal, rtol=1e-6, atol=1e-5, label="STL robust seas"
    )
    _assert_close(stl_so["weights"], stl_sm.weights, rtol=1e-5, atol=1e-5, label="STL robust w")

    if HAS_RSCRIPT:
        r_stl = _run_r_json(
            f"""
            x <- ts({_r_vec(y_out)}, frequency = 12)
            s <- stl(x, s.window = 7, s.degree = 1, t.degree = 1, l.degree = 1,
                     s.jump = 1, t.jump = 1, l.jump = 1, inner = 2, outer = 15, robust = TRUE)
            cat(sprintf('{{"trend":%s,"seasonal":%s,"weights":%s}}',
                to_json_vec(s$time.series[, "trend"]),
                to_json_vec(s$time.series[, "seasonal"]),
                to_json_vec(s$weights)))
            """
        )
        _assert_close(np.asarray(r_stl["weights"])[outlier_idxs], np.zeros(3), rtol=0.0, atol=1e-12)
        _assert_close(stl_so["trend"], r_stl["trend"], rtol=2e-3, atol=3e-2, label="R STL robust")
        _assert_close(
            stl_so["seasonal"], r_stl["seasonal"], rtol=1e-2, atol=3e-2, label="R STL robust seas"
        )

    # 2. Christiano-Fitzgerald filter (`drift=False`) on `macrodata` vs `statsmodels.cffilter`
    md = macrodata.load_pandas().data
    y_gdp = np.log(md["realgdp"].to_numpy(float))
    cf_so = so.tsa.cf_filter(y_gdp, low=6.0, high=32.0, drift=False)
    cf_c, cf_t = cffilter(y_gdp, low=6, high=32, drift=False)
    _assert_close(cf_so["cycle"], cf_c, rtol=1e-12, atol=1e-12, label="CF(drift=False) cycle")
    _assert_close(cf_so["trend"], cf_t, rtol=1e-12, atol=1e-12, label="CF(drift=False) trend")

    # 3. MSTL on multi-seasonal series (`robust=False` exact parity & `robust=True` outlier check)
    t_m = np.arange(360, dtype=float)
    s7_true = 3.0 * np.sin(2.0 * np.pi * t_m / 7.0)
    s30_true = 2.0 * np.cos(2.0 * np.pi * t_m / 30.0)
    y_multi = 10.0 + 0.05 * t_m + s7_true + s30_true + rng.normal(0.0, 0.25, size=360)
    mstl_nr_so = so.tsa.mstl_decompose(
        y_multi, periods=[7, 30], iterate=2, robust=False, seasonal=7
    )
    mstl_nr_sm = MSTL(
        y_multi, periods=[7, 30], windows=[7, 7], iterate=2, stl_kwargs={"robust": False}
    ).fit()
    _assert_close(
        mstl_nr_so["trend"] + mstl_nr_so["seasonals"].sum(axis=0) + mstl_nr_so["resid"],
        y_multi,
        rtol=1e-12,
        atol=1e-12,
    )
    _assert_close(mstl_nr_so["trend"], mstl_nr_sm.trend, rtol=1e-4, atol=1e-4, label="MSTL trend")
    _assert_close(
        mstl_nr_so["seasonals"][0], mstl_nr_sm.seasonal[:, 0], rtol=1e-3, atol=1e-3, label="MSTL s0"
    )
    _assert_close(
        mstl_nr_so["seasonals"][1], mstl_nr_sm.seasonal[:, 1], rtol=1e-3, atol=1e-3, label="MSTL s1"
    )

    mstl_r_so = so.tsa.mstl_decompose(y_multi, periods=[7, 30], iterate=2, robust=True, seasonal=7)
    mstl_r_sm = MSTL(
        y_multi, periods=[7, 30], windows=[7, 7], iterate=2, stl_kwargs={"robust": True}
    ).fit()
    _assert_close(
        mstl_r_so["trend"] + mstl_r_so["seasonals"].sum(axis=0) + mstl_r_so["resid"],
        y_multi,
        rtol=1e-12,
        atol=1e-12,
    )
    assert np.corrcoef(mstl_r_so["seasonals"][0], s7_true)[0, 1] > 0.995
    assert np.corrcoef(mstl_r_so["seasonals"][1], s30_true)[0, 1] > 0.99
    _assert_close(mstl_r_so["trend"], mstl_r_sm.trend, rtol=5e-3, atol=5e-2, label="MSTL rob trend")
    _assert_close(
        mstl_r_so["seasonals"][1],
        mstl_r_sm.seasonal[:, 1],
        rtol=2e-2,
        atol=5e-2,
        label="MSTL rob s1",
    )

    # Weekly `co2` dataset (with interpolated missing obs, 10 years so m=10 >= span=7)
    y_co2 = sm_co2.load_pandas().data.interpolate()["co2"].to_numpy(float)[:520]
    stl_co2 = so.tsa.stl_decompose(y_co2, period=52, seasonal=7, robust=False)
    stl_co2_sm = STL(y_co2, period=52, seasonal=7, robust=False).fit()
    _assert_close(stl_co2["trend"], stl_co2_sm.trend, rtol=1e-10, atol=1e-10)
    _assert_close(stl_co2["seasonal"], stl_co2_sm.seasonal, rtol=1e-10, atol=1e-10)


def test_stl_span_exceeds_subseries_length_bandwidth() -> None:
    y_co2_5y = sm_co2.load_pandas().data.interpolate()["co2"].to_numpy(float)[:260]
    stl_so = so.tsa.stl_decompose(y_co2_5y, period=52, seasonal=7, robust=False)
    stl_sm = STL(y_co2_5y, period=52, seasonal=7, robust=False).fit()
    _assert_close(stl_so["trend"], stl_sm.trend, rtol=1e-10, atol=1e-10)
    _assert_close(stl_so["seasonal"], stl_sm.seasonal, rtol=1e-10, atol=1e-10)


def test_stl_robust_consecutive_zero_weight_loess_guard() -> None:
    ee = elec_equip.load_pandas().data.iloc[:, 0].to_numpy(float)
    ee_out = ee.copy()
    ee_out[30] += 45.0
    ee_out[110] -= 50.0
    ee_out[190] += 40.0
    stl_so = so.tsa.stl_decompose(ee_out, period=12, seasonal=7, robust=True)
    stl_sm = STL(ee_out, period=12, seasonal=7, robust=True).fit()
    _assert_close(stl_so["trend"], stl_sm.trend, rtol=1e-4, atol=1e-3)
    _assert_close(stl_so["seasonal"], stl_sm.seasonal, rtol=1e-4, atol=1e-3)


def test_kalman_multivariate_stationary_diffuse_intercepts_missing_ucm_and_dfm() -> None:
    # 1. Multivariate m=2, p=2 Kalman filter & smoother: stationary + diffuse, c & d, missing NaNs
    rng = np.random.default_rng(42)
    t_len = 80
    z_m = np.array([[1.0, 0.3], [-0.2, 1.0]])
    t_m = np.array([[0.7, 0.15], [-0.1, 0.6]])
    r_m = np.eye(2)
    q_m = np.array([[0.5, 0.1], [0.1, 0.4]])
    h_m = np.array([[0.8, 0.05], [0.05, 0.6]])
    d_vec = np.array([1.2, -0.7])
    c_vec = np.array([0.4, -0.3])

    alpha = np.zeros((t_len, 2))
    y_mv = np.zeros((t_len, 2))
    for t in range(t_len):
        if t > 0:
            alpha[t] = c_vec + t_m @ alpha[t - 1] + rng.multivariate_normal([0.0, 0.0], q_m)
        y_mv[t] = d_vec + z_m @ alpha[t] + rng.multivariate_normal([0.0, 0.0], h_m)
    y_miss = y_mv.copy()
    y_miss[10, 0] = np.nan
    y_miss[25, :] = np.nan
    y_miss[50, 1] = np.nan

    def _ref_kalman(
        y_obs: np.ndarray, a0: np.ndarray, p0: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        n = len(y_obs)
        a_filt = np.zeros((n, 2))
        a_pred = np.zeros((n, 2))
        p_pred = np.zeros((n, 2, 2))
        llf = 0.0
        a, p_cov = a0.copy(), p0.copy()
        ks_store: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for t in range(n):
            a_pred[t] = a
            p_pred[t] = p_cov
            obs = np.isfinite(y_obs[t])
            if np.any(obs):
                zo = z_m[obs]
                do = d_vec[obs]
                ho = h_m[np.ix_(obs, obs)]
                yo = y_obs[t, obs]
                v = yo - (zo @ a + do)
                f_mat = zo @ p_cov @ zo.T + ho
                f_inv = np.linalg.inv(f_mat)
                k_gain = p_cov @ zo.T @ f_inv
                a_f = a + k_gain @ v
                ikz = np.eye(2) - k_gain @ zo
                p_f = ikz @ p_cov @ ikz.T + k_gain @ ho @ k_gain.T
                _, logdet = np.linalg.slogdet(f_mat)
                llf += -0.5 * (len(yo) * np.log(2.0 * np.pi) + logdet + float(v @ f_inv @ v))
                l_mat = t_m @ ikz
                ks_store.append((zo, f_inv, v, l_mat))
            else:
                a_f, p_f = a.copy(), p_cov.copy()
                ks_store.append((np.zeros((0, 2)), np.zeros((0, 0)), np.zeros(0), t_m.copy()))
            a_filt[t] = a_f
            a = t_m @ a_f + c_vec
            p_cov = t_m @ p_f @ t_m.T + r_m @ q_m @ r_m.T
        # Durbin-Koopman backward state smoother recursion
        r_vec = np.zeros(2)
        a_smooth = np.zeros((n, 2))
        for t in range(n - 1, -1, -1):
            zo, f_inv, v, l_mat = ks_store[t]
            r_prev = (zo.T @ (f_inv @ v) if len(v) > 0 else 0.0) + l_mat.T @ r_vec
            a_smooth[t] = a_pred[t] + p_pred[t] @ r_prev
            r_vec = r_prev
        return llf, a_filt, a_smooth

    a0_stat = np.linalg.solve(np.eye(2) - t_m, c_vec)
    p0_stat = np.linalg.solve(np.eye(4) - np.kron(t_m, t_m), (r_m @ q_m @ r_m.T).ravel()).reshape(
        2, 2
    )
    ll_st, af_st, as_st = _ref_kalman(y_miss, a0_stat, p0_stat)
    ks_st = so.tsa.kalman_smoother(
        y_miss, z_m, t_m, r_m, q_m, h_m, d=d_vec, c=c_vec, init="stationary"
    )
    _assert_close(ks_st["filter"]["log_likelihood"], ll_st, rtol=1e-12, atol=1e-12)
    _assert_close(ks_st["filter"]["filtered_states"], af_st, rtol=1e-12, atol=1e-12)
    _assert_close(ks_st["smoothed_states"], as_st, rtol=1e-12, atol=1e-12)

    ll_df, af_df, as_df = _ref_kalman(y_miss, np.zeros(2), 1e6 * np.eye(2))
    ks_df = so.tsa.kalman_smoother(
        y_miss, z_m, t_m, r_m, q_m, h_m, d=d_vec, c=c_vec, init="diffuse", diffuse_kappa=1e6
    )
    _assert_close(ks_df["filter"]["log_likelihood"], ll_df, rtol=1e-11, atol=1e-11)
    _assert_close(ks_df["filter"]["filtered_states"], af_df, rtol=1e-11, atol=1e-11)
    _assert_close(ks_df["smoothed_states"], as_df, rtol=1e-10, atol=1e-10)

    # 2. `fit_ucm` across `local_level` (classic Nile), `local_linear_trend`,
    #    `random_walk_with_drift`, and `seasonal=12` (`elec_equip`) vs statsmodels
    y_nile = nile.load_pandas().data["volume"].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uc_nile_so = so.tsa.fit_ucm(y_nile, level="local_level", forecast_steps=5)
        # The diffuse prior scales with sample variance in observation units.
        # A fixed 1e6 changes the first innovation and its likelihood by 4.51.
        nile_model = UnobservedComponents(
            y_nile,
            level="local level",
            initialization="approximate_diffuse",
            initial_variance=1e6 * np.var(y_nile, ddof=1),
            loglikelihood_burn=0,
        )
        uc_nile_sm = nile_model.fit(disp=False)
    nile_params = [uc_nile_so["sigma2_irregular"], uc_nile_so["sigma2_level"]]
    _assert_close(uc_nile_so["log_likelihood"], nile_model.loglike(nile_params), rtol=0, atol=1e-8)
    _assert_close(uc_nile_so["log_likelihood"], uc_nile_sm.llf, rtol=1e-4, atol=1e-2)
    _assert_close(nile_params, uc_nile_sm.params, rtol=2e-2, atol=50.0)
    _assert_close(uc_nile_so["forecast"]["mean"][:, 0], uc_nile_sm.forecast(5), rtol=2e-3, atol=1.0)

    y_llt = np.cumsum(0.5 + np.cumsum(rng.normal(0.0, 0.1, size=120))) + rng.normal(
        0.0, 1.0, size=120
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uc_llt_so = so.tsa.fit_ucm(y_llt, level="local_linear_trend", forecast_steps=4)
        uc_llt_sm = UnobservedComponents(y_llt, level="local linear trend").fit(disp=False)
        uc_rwd_so = so.tsa.fit_ucm(y_llt, level="random_walk_with_drift", forecast_steps=4)
        uc_rwd_sm = UnobservedComponents(y_llt, level="local linear deterministic trend").fit(
            disp=False
        )
    _assert_close(
        [uc_llt_so["sigma2_irregular"], uc_llt_so["sigma2_level"], uc_llt_so["sigma2_trend"]],
        uc_llt_sm.params,
        rtol=2e-2,
        atol=1e-3,
    )
    _assert_close(uc_llt_so["forecast"]["mean"][:, 0], uc_llt_sm.forecast(4), rtol=1e-3, atol=1e-3)
    _assert_close(
        [uc_rwd_so["sigma2_irregular"], uc_rwd_so["sigma2_level"]],
        uc_rwd_sm.params,
        rtol=1e-2,
        atol=1e-3,
    )
    _assert_close(uc_rwd_so["forecast"]["mean"][:, 0], uc_rwd_sm.forecast(4), rtol=1e-3, atol=1e-3)

    ee = elec_equip.load_pandas().data.iloc[:, 0].to_numpy(float)[:120]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uc_s_so = so.tsa.fit_ucm(ee, level="local_level", seasonal=12, forecast_steps=6)
        uc_s_sm = UnobservedComponents(ee, level="local level", seasonal=12).fit(disp=False)
    _assert_close(
        [uc_s_so["sigma2_irregular"], uc_s_so["sigma2_level"], uc_s_so["sigma2_seasonal"]],
        uc_s_sm.params,
        rtol=1e-2,
        atol=1e-3,
    )
    _assert_close(uc_s_so["forecast"]["mean"][:, 0], uc_s_sm.forecast(6), rtol=1e-3, atol=1e-3)

    # UCM with stochastic cycle (seed=7 where frequency does not hit lower-bound diffuse trap)
    rng_c = np.random.default_rng(7)
    t_c7 = np.arange(150, dtype=float)
    cyc7, cyc7_s = np.zeros(150), np.zeros(150)
    for t in range(1, 150):
        lam7 = 2.0 * np.pi / 20.0
        cyc7[t] = 0.9 * (np.cos(lam7) * cyc7[t - 1] + np.sin(lam7) * cyc7_s[t - 1]) + rng_c.normal(
            0.0, 0.5
        )
        cyc7_s[t] = 0.9 * (
            -np.sin(lam7) * cyc7[t - 1] + np.cos(lam7) * cyc7_s[t - 1]
        ) + rng_c.normal(0.0, 0.5)
    y_c7 = 10.0 + 0.1 * t_c7 + cyc7 + rng_c.normal(0.0, 0.2, size=150)
    uc_c7 = so.tsa.fit_ucm(y_c7, level="local_linear_trend", cycle=True, forecast_steps=4)
    assert uc_c7["cycle"] is not None and uc_c7["cycle"].shape == (150,)
    assert uc_c7["sigma2_cycle"] > 0.1 and 0.7 < uc_c7["cycle_params"][0] < 0.98
    assert abs(uc_c7["cycle_params"][1] - 2.0 * np.pi / 20.0) < 0.1

    # 3. `fit_dfm` (1-factor on macrodata growth rates & 2-factor synthetic) vs DynamicFactor
    md = macrodata.load_pandas().data
    d_mac = np.column_stack(
        [
            np.diff(np.log(md["realgdp"])),
            np.diff(np.log(md["realcons"])),
            np.diff(np.log(md["realinv"])),
            np.diff(np.log(md["realdpi"])),
        ]
    )
    d_mac = (d_mac - d_mac.mean(axis=0)) / d_mac.std(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dfm1_so = so.tsa.fit_dfm(d_mac, n_factors=1, factor_order=1, max_iter=200)
        dfm1_sm = DynamicFactor(d_mac, k_factors=1, factor_order=1).fit(disp=False)
    assert (
        abs(np.corrcoef(dfm1_so["smoothed_factors"][:, 0], dfm1_sm.factors.smoothed[0])[0, 1])
        > 0.999
    )
    assert abs(dfm1_so["log_likelihood"] - dfm1_sm.llf) < 1.0

    f1, f2 = np.zeros(180), np.zeros(180)
    for t in range(1, 180):
        f1[t] = 0.8 * f1[t - 1] + rng.normal()
        f2[t] = 0.6 * f2[t - 1] + rng.normal()
    l_true = np.array([[1.0, 0.0], [0.8, 0.2], [0.9, -0.1], [0.1, 1.0], [-0.2, 0.9], [0.0, 0.8]])
    y_2f = np.column_stack([f1, f2]) @ l_true.T + rng.normal(0.0, 0.4, size=(180, 6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dfm2_so = so.tsa.fit_dfm(y_2f, n_factors=2, factor_order=1, max_iter=200)
        dfm2_sm = DynamicFactor(y_2f, k_factors=2, factor_order=1).fit(disp=False)
    f_so = dfm2_so["smoothed_factors"]
    f_sm = dfm2_sm.factors.smoothed.T
    p_so = f_so @ np.linalg.pinv(f_so)
    for j in range(2):
        r2_j = 1.0 - np.var(f_sm[:, j] - p_so @ f_sm[:, j]) / np.var(f_sm[:, j])
        assert r2_j > 0.995


def test_ucm_stochastic_cycle_mle_recovery() -> None:
    rng = np.random.default_rng(42)
    t_c = np.arange(240, dtype=float)
    cyc, cyc_s = np.zeros(240), np.zeros(240)
    rho_c, lam_c = 0.92, 2.0 * np.pi / 16.0
    for t in range(1, 240):
        cyc[t] = rho_c * (np.cos(lam_c) * cyc[t - 1] + np.sin(lam_c) * cyc_s[t - 1]) + rng.normal(
            0.0, 0.8
        )
        cyc_s[t] = rho_c * (
            -np.sin(lam_c) * cyc[t - 1] + np.cos(lam_c) * cyc_s[t - 1]
        ) + rng.normal(0.0, 0.8)
    y_c = 10.0 + 0.05 * t_c + cyc + rng.normal(0.0, 0.2, size=240)

    uc_so = so.tsa.fit_ucm(y_c, level="local_linear_trend", cycle=True, forecast_steps=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uc_sm = UnobservedComponents(
            y_c, level="local linear trend", cycle=True, stochastic_cycle=True, damped_cycle=True
        ).fit(disp=False)
    assert abs(uc_sm.params[4] - lam_c) < 0.1
    assert abs(uc_so["cycle_params"][1] - lam_c) < 0.15


def test_sarima_sarimax_airpassengers_co2_lynx_macrodata_auto_arima_ets_and_theta() -> None:
    y_nile = nile.load_pandas().data["volume"].to_numpy(float)
    md = macrodata.load_pandas().data
    d_gdp = np.diff(np.log(md["realgdp"].to_numpy(float))) * 100.0
    d_cons = np.diff(np.log(md["realcons"].to_numpy(float))) * 100.0

    # 1. `macrodata` ARMA(1,1) with `include_constant=True` & SARIMAX with exogenous regressor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ar_c_sm = SARIMAX(d_gdp, order=(1, 0, 1), trend="c").fit(disp=False)
        sx_sm = SARIMAX(d_gdp, exog=d_cons[:, None], order=(1, 0, 1), trend="c").fit(disp=False)
    ar_c_so = so.tsa.fit_arima(d_gdp, order=(1, 0, 1), include_constant=True, forecast_steps=4)
    _assert_close(ar_c_so.log_likelihood, ar_c_sm.llf, rtol=1e-5, atol=1e-4)
    _assert_close(
        ar_c_so.constant,
        float(ar_c_sm.params[0] / (1.0 - ar_c_sm.arparams[0])),
        rtol=1e-3,
        atol=1e-3,
    )
    _assert_close(ar_c_so.ar_coefs, ar_c_sm.arparams, rtol=1e-3, atol=1e-3)
    _assert_close(ar_c_so.ma_coefs, ar_c_sm.maparams, rtol=1e-3, atol=1e-3)
    _assert_close(ar_c_so.forecast()["mean"], ar_c_sm.forecast(4), rtol=1e-3, atol=1e-3)

    ex_fut = np.full((4, 1), float(np.mean(d_cons)))
    sx_so = so.tsa.fit_arima(
        d_gdp,
        order=(1, 0, 1),
        exog=d_cons[:, None],
        include_constant=True,
        forecast_steps=4,
        exog_future=ex_fut,
    )
    _assert_close(sx_so.log_likelihood, sx_sm.llf, rtol=1e-5, atol=1e-4)
    _assert_close(sx_so.forecast()["mean"], sx_sm.forecast(4, exog=ex_fut), rtol=1e-3, atol=1e-3)

    # 2. Classic R `AirPassengers`, `co2`, `lynx`, `sunspot.year` SARIMA / ARMA parity
    if HAS_RSCRIPT:
        ap = _load_r_series("AirPassengers")
        log_ap = np.log(ap)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ap_sm = SARIMAX(log_ap, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), trend="n").fit(
                disp=False
            )
        ap_so = so.tsa.fit_arima(
            log_ap,
            order=(0, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            include_constant=False,
            forecast_steps=12,
        )
        _assert_close(ap_so.log_likelihood, ap_sm.llf, rtol=1e-5, atol=1e-4)
        _assert_close(ap_so.ma_coefs, ap_sm.maparams, rtol=2e-3, atol=1e-3)
        _assert_close(ap_so.sma_coefs, ap_sm.params[1:2], rtol=2e-3, atol=1e-3)
        fc_sm = ap_sm.get_forecast(12)
        ci_sm = fc_sm.conf_int(alpha=0.05)
        _assert_close(ap_so.forecast()["mean"], fc_sm.predicted_mean, rtol=1e-4, atol=1e-4)
        _assert_close(ap_so.forecast()["std_errors"], fc_sm.se_mean, rtol=1e-3, atol=1e-4)
        _assert_close(ap_so.forecast()["lower"], ci_sm[:, 0], rtol=1e-3, atol=2e-4)
        _assert_close(ap_so.forecast()["upper"], ci_sm[:, 1], rtol=1e-3, atol=2e-4)

        # Live R `stats::arima` observed-Hessian SE parity on Airline model & log(lynx) AR(2)
        r_ap = _run_r_json(
            """
            fit <- arima(log(AirPassengers), order=c(0,1,1),
                         seasonal=list(order=c(0,1,1), period=12), method="ML")
            cat(sprintf('{"coef":%s,"se":%s,"sigma2":%.17g,"llf":%.17g}',
                to_json_vec(coef(fit)), to_json_vec(sqrt(diag(vcov(fit)))),
                fit$sigma2, fit$loglik))
            """
        )
        _assert_close(
            ap_so.params[:2], r_ap["coef"], rtol=1e-3, atol=1e-4, label="R Airline coef"
        )
        _assert_close(
            ap_so.std_errors[:2], r_ap["se"], rtol=2e-3, atol=1e-4, label="R Airline SE"
        )

        lynx = np.log(_load_r_series("lynx"))
        r_lynx = _run_r_json(
            """
            fit <- arima(log(lynx), order=c(2,0,0), method="ML")
            pr <- predict(fit, n.ahead=5)
            cat(sprintf('{"coef":%s,"se":%s,"sigma2":%.17g,"llf":%.17g,"pred":%s}',
                to_json_vec(coef(fit)), to_json_vec(sqrt(diag(vcov(fit)))),
                fit$sigma2, fit$loglik, to_json_vec(pr$pred)))
            """
        )
        lynx_so = so.tsa.fit_arima(lynx, order=(2, 0, 0), include_constant=True, forecast_steps=5)
        _assert_close(lynx_so.ar_coefs, r_lynx["coef"][:2], rtol=1e-5, atol=1e-5)
        _assert_close(lynx_so.constant, r_lynx["coef"][2], rtol=1e-5, atol=1e-5)
        _assert_close(lynx_so.log_likelihood, r_lynx["llf"], rtol=1e-8, atol=1e-8)
        _assert_close(
            lynx_so.std_errors[:3],
            [r_lynx["se"][2], r_lynx["se"][0], r_lynx["se"][1]],
            rtol=1e-3,
            atol=1e-4,
        )
        _assert_close(lynx_so.forecast()["mean"], r_lynx["pred"], rtol=1e-5, atol=1e-5)

        r_co2 = _load_r_series("co2")[:240]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            co2_sm = SARIMAX(r_co2, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), trend="n").fit(
                disp=False
            )
        co2_so = so.tsa.fit_arima(
            r_co2,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            include_constant=False,
            forecast_steps=6,
        )
        _assert_close(co2_so.log_likelihood, co2_sm.llf, rtol=1e-4, atol=1e-2)
        _assert_close(co2_so.forecast()["mean"], co2_sm.forecast(6), rtol=1e-3, atol=5e-3)

        # Seasonal ETS(MAM) and seasonal Theta(period=12) on `AirPassengers`
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mam_sm = ETSModel(
                ap, error="mul", trend="add", seasonal="mul", seasonal_periods=12
            ).fit(disp=False)
        mam_so = so.tsa.fit_ets(
            ap,
            error="multiplicative",
            trend="additive",
            seasonal="multiplicative",
            period=12,
            forecast_steps=6,
        )
        _assert_close(mam_so["log_likelihood"], mam_sm.llf, rtol=1e-3, atol=0.1)
        _assert_close(mam_so["forecast"]["mean"], mam_sm.forecast(6), rtol=2e-3, atol=0.5)

        th12_so = so.tsa.fit_theta(ap, period=12, forecast_steps=12)
        th12_sm = ThetaModel(ap, period=12, deseasonalize=True, method="mul").fit()
        _assert_close(th12_so["alpha"], th12_sm.params["alpha"], rtol=1e-3, atol=1e-3)
        _assert_close(th12_so["b0"], th12_sm.params["b0"], rtol=1e-6, atol=1e-6)
        _assert_close(
            th12_so["forecast"]["mean"], th12_sm.forecast(12).values, rtol=1e-4, atol=1e-2
        )

        # Seasonal Auto-ARIMA on `log(AirPassengers)`
        aa_s = so.tsa.fit_auto_arima(
            log_ap,
            max_p=2,
            max_d=1,
            max_q=2,
            period=12,
            max_sp=1,
            max_sd=1,
            max_sq=1,
            criterion="aicc",
            max_models=25,
            forecast_steps=6,
        )
        assert aa_s.seasonal_order[3] == 12 and aa_s.log_likelihood >= ap_sm.llf - 1.0
        _assert_close(aa_s.forecast()["mean"], ap_sm.forecast(6), rtol=2e-2, atol=0.05)

        # Classic R `sunspot.year` sanity check via Auto-ARIMA
        sun_yr = _load_r_series("sunspot.year")
        aa_sun = so.tsa.fit_auto_arima(sun_yr, max_p=3, max_d=1, max_q=2, criterion="bic")
        assert aa_sun.order[0] >= 1 and np.isfinite(aa_sun.bic)

    # 3. Non-seasonal ETS variants (`ANN`, `AAN`, `AAdN`, `MNN`, `MAN`) & Theta on `Nile`
    for code, err, tr, sm_kw in [
        ("ANN", "additive", "none", {"error": "add", "trend": None, "damped_trend": False}),
        ("AAN", "additive", "additive", {"error": "add", "trend": "add", "damped_trend": False}),
        (
            "AAdN",
            "additive",
            "additive_damped",
            {"error": "add", "trend": "add", "damped_trend": True},
        ),
        ("MNN", "multiplicative", "none", {"error": "mul", "trend": None, "damped_trend": False}),
        (
            "MAN",
            "multiplicative",
            "additive",
            {"error": "mul", "trend": "add", "damped_trend": False},
        ),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e_sm = ETSModel(y_nile, **sm_kw).fit(disp=False)
        e_so = so.tsa.fit_ets(y_nile, error=err, trend=tr, forecast_steps=6)
        # Note: on AAdN StatOxide finds a strictly higher log-likelihood than statsmodels
        assert e_so["log_likelihood"] >= e_sm.llf - 0.5, f"ETS({code}) llf too low"
        if code != "AAdN":
            _assert_close(
                e_so["forecast"]["mean"],
                e_sm.forecast(6),
                rtol=5e-3,
                atol=5.0,
                label=f"ETS({code}) fc",
            )

    th1_so = so.tsa.fit_theta(y_nile, period=1, forecast_steps=6)
    th1_sm = ThetaModel(y_nile, period=1, deseasonalize=False).fit()
    _assert_close(th1_so["alpha"], th1_sm.params["alpha"], rtol=1e-3, atol=1e-3)
    _assert_close(th1_so["b0"], th1_sm.params["b0"], rtol=1e-6, atol=1e-6)
    _assert_close(th1_so["forecast"]["mean"], th1_sm.forecast(6).values, rtol=1e-3, atol=0.1)

    # 4. Auto-ARIMA criteria (`aic`, `aicc`, `bic`) on `macrodata`
    aa_aic = so.tsa.fit_auto_arima(d_gdp, max_p=3, max_d=1, max_q=3, criterion="aic")
    aa_aicc = so.tsa.fit_auto_arima(d_gdp, max_p=3, max_d=1, max_q=3, criterion="aicc")
    aa_bic = so.tsa.fit_auto_arima(d_gdp, max_p=3, max_d=1, max_q=3, criterion="bic")
    assert aa_aic.order[1] == 0 and aa_aicc.order[1] == 0 and aa_bic.order[1] == 0
    # BIC penalizes complexity more strongly than AIC
    assert sum(aa_bic.order) <= sum(aa_aic.order)


def test_ets_additive_seasonal_aaa_boundary_convergence() -> None:
    ee = elec_equip.load_pandas().data.iloc[:, 0].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e_sm = ETSModel(ee, error="add", trend="add", seasonal="add", seasonal_periods=12).fit(
            disp=False
        )
    e_so = so.tsa.fit_ets(
        ee, error="additive", trend="additive", seasonal="additive", period=12, forecast_steps=6
    )
    assert e_so["log_likelihood"] >= e_sm.llf - 1.0


def test_johansen_vecm_all_five_det_orders_svar_ab_local_projections_and_markov_switching() -> None:
    md = macrodata.load_pandas().data
    y_md = np.column_stack([np.log(md["realgdp"]), np.log(md["realcons"]), np.log(md["realinv"])])
    dd = danish_data.load_pandas().data[["lrm", "lry", "ibo", "ide"]].to_numpy(float)
    ii = interest_inflation.load_pandas().data[["Dp", "R"]].to_numpy(float)

    # 1. Johansen test on `danish_data` & `macrodata` (`no_det`, `const`) vs statsmodels
    for name, arr in (("danish", dd), ("macrodata", y_md)):
        for so_det, sm_det in (("no_det", -1), ("const", 0)):
            j_so = so.tsa.johansen_test(arr, lags=2, det_order=so_det)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                j_sm = coint_johansen(arr, det_order=sm_det, k_ar_diff=1)
            _assert_close(
                j_so["trace_stats"], j_sm.lr1, rtol=1e-7, atol=1e-7, label=f"Joh {name} {so_det}"
            )
            _assert_close(
                j_so["max_eig_stats"], j_sm.lr2, rtol=1e-7, atol=1e-7, label=f"Joh {name} {so_det}"
            )

    # 2. VECM across ALL 5 Johansen deterministic cases vs statsmodels.VECM
    for so_det, sm_det in [
        ("no_det", "n"),
        ("restricted_const", "ci"),
        ("const", "co"),
        ("restricted_trend", "coli"),
        ("trend", "colo"),
    ]:
        v_so = so.tsa.fit_vecm(y_md, lags=2, coint_rank=1, det_order=so_det, forecast_steps=5)
        v_sm = VECM(y_md, k_ar_diff=1, coint_rank=1, deterministic=sm_det).fit()
        j_all = so.tsa.johansen_test(y_md, lags=2, det_order=so_det)
        _assert_close(v_so["eigenvalues"], j_all["eigenvalues"], rtol=1e-12, atol=1e-12)
        pi_sm = (v_sm.alpha @ v_sm.beta.T)[:, :3]
        _assert_close(v_so["pi_mat"], pi_sm, rtol=1e-10, atol=1e-10, label=f"VECM Pi {so_det}")
        _assert_close(
            v_so["forecast"],
            v_sm.predict(steps=5),
            rtol=1e-10,
            atol=1e-10,
            label=f"VECM fc {so_det}",
        )
        _assert_close(
            v_so["sigma"], v_sm.sigma_u, rtol=1e-10, atol=1e-10, label=f"VECM sig {so_det}"
        )
        _assert_close(v_so["log_likelihood"], float(np.real(v_sm.llf)), rtol=1e-10, atol=1e-10)

    # Classic Lutkepohl `interest_inflation` VECM(ci, lags=4)
    v_ii_so = so.tsa.fit_vecm(
        ii, lags=4, coint_rank=1, det_order="restricted_const", forecast_steps=4
    )
    v_ii_sm = VECM(ii, k_ar_diff=3, coint_rank=1, deterministic="ci").fit()
    _assert_close(
        v_ii_so["pi_mat"], (v_ii_sm.alpha @ v_ii_sm.beta.T)[:, :2], rtol=1e-10, atol=1e-10
    )
    _assert_close(v_ii_so["forecast"], v_ii_sm.predict(steps=4), rtol=1e-10, atol=1e-10)

    # 3. SVAR (`ident="ab"`): recursive AB, B-model, and overidentified AB vs statsmodels.SVAR & exact MLE
    dy_md = np.diff(y_md, axis=0) * 100.0
    a_rec = [[1.0, 0.0, 0.0], [None, 1.0, 0.0], [None, None, 1.0]]
    b_dg = [[None, 0.0, 0.0], [0.0, None, 0.0], [0.0, 0.0, None]]
    sv_ab = so.tsa.fit_svar(
        dy_md, lags=2, trend="c", ident="ab", a_mask=a_rec, b_mask=b_dg, irf_steps=4, fevd_steps=4
    )
    p_ab = sv_ab["impact_mat"]
    sig_mle = sv_ab["var_fit"]["sigma_mle"]
    _assert_close(np.linalg.solve(sv_ab["a_mat"], sv_ab["b_mat"]), p_ab, rtol=1e-12, atol=1e-12)
    _assert_close(p_ab @ p_ab.T, sig_mle, rtol=1e-7, atol=1e-7, label="SVAR AB P P' == Sigma_mle")

    a_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    b_lt = [[None, 0.0, 0.0], [None, None, 0.0], [None, None, None]]
    sv_b = so.tsa.fit_svar(dy_md, lags=2, trend="c", ident="ab", a_mask=a_id, b_mask=b_lt)
    _assert_close(
        sv_b["impact_mat"] @ sv_b["impact_mat"].T, sig_mle, rtol=1e-7, atol=1e-7, label="SVAR B"
    )

    # Overidentified AB model verified against both exact closed-form MLE and statsmodels.SVAR
    a_ov = [[1.0, 0.0, 0.0], [None, 1.0, 0.0], [0.0, 0.0, 1.0]]
    sv_ov = so.tsa.fit_svar(dy_md, lags=2, trend="c", ident="ab", a_mask=a_ov, b_mask=b_dg)
    a10_exact = -sig_mle[1, 0] / sig_mle[0, 0]
    b_exact = np.array(
        [
            np.sqrt(sig_mle[0, 0]),
            np.sqrt(sig_mle[1, 1] - sig_mle[1, 0] ** 2 / sig_mle[0, 0]),
            np.sqrt(sig_mle[2, 2]),
        ]
    )
    _assert_close(sv_ov["a_mat"][1, 0], a10_exact, rtol=1e-6, atol=1e-6)
    _assert_close(np.abs(np.diag(sv_ov["b_mat"])), b_exact, rtol=1e-6, atol=1e-6)

    a_sm_ov = np.array([[1.0, 0.0, 0.0], ["E", 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=object)
    b_sm_dg = np.array([["E", 0.0, 0.0], [0.0, "E", 0.0], [0.0, 0.0, "E"]], dtype=object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm_ov = SVAR(dy_md, svar_type="AB", A=a_sm_ov, B=b_sm_dg).fit(
            maxlags=2, trend="c", solver="bfgs", maxiter=1000
        )
    df_scale = np.sqrt(sv_ov["var_fit"]["n_obs"] / sv_ov["var_fit"]["df_resid"])
    _assert_close(sv_ov["a_mat"], sm_ov.A, rtol=1e-5, atol=1e-5)
    _assert_close(
        np.abs(np.diag(sv_ov["b_mat"])) * df_scale, np.abs(np.diag(sm_ov.B)), rtol=1e-5, atol=1e-5
    )

    # 4. Local Projections exact horizon-by-horizon OLS + Newey-West HAC parity vs statsmodels
    y_lp = np.diff(np.log(md["realgdp"].to_numpy(float))) * 100.0
    s_lp = np.diff(md["tbilrate"].to_numpy(float))
    c_lp = (np.diff(np.log(md["cpi"].to_numpy(float))) * 100.0)[:, None]
    h_max, p_lags = 6, 3
    lp_so = so.tsa.fit_local_projections(y_lp, s_lp, controls=c_lp, max_horizon=h_max, lags=p_lags)
    t_lp = len(y_lp)
    for h in range(h_max + 1):
        t_idx = np.arange(p_lags, t_lp - h)
        y_dep = y_lp[t_idx + h]
        cols = [np.ones(len(t_idx)), s_lp[t_idx]]
        cols.extend(y_lp[t_idx - j] for j in range(1, p_lags + 1))
        cols.extend(s_lp[t_idx - j] for j in range(1, p_lags + 1))
        cols.append(c_lp[t_idx, 0])
        x_lp = np.column_stack(cols)
        fit_sm = sm.OLS(y_dep, x_lp).fit(
            cov_type="HAC", cov_kwds={"maxlags": h, "use_correction": False}
        )
        assert int(lp_so["n_obs"][h]) == len(t_idx)
        _assert_close(lp_so["irf"][h], fit_sm.params[1], rtol=1e-12, atol=1e-12, label=f"LP h={h}")
        _assert_close(
            lp_so["std_errors"][h], fit_sm.bse[1], rtol=1e-12, atol=1e-12, label=f"LP SE h={h}"
        )

    # 5. Markov Switching: AR(1), AR(2), exogenous `x`, and `k_regimes=3` vs statsmodels
    rng = np.random.default_rng(2026)
    t_ms = 350
    s_reg = np.zeros(t_ms, dtype=int)
    p_tr = np.array([[0.94, 0.06], [0.08, 0.92]])
    for t in range(1, t_ms):
        s_reg[t] = 0 if rng.uniform() < p_tr[s_reg[t - 1], 0] else 1

    y_ar1 = np.zeros(t_ms)
    for t in range(1, t_ms):
        y_ar1[t] = (
            (-1.5 + 0.3 * y_ar1[t - 1]) if s_reg[t] == 0 else (2.0 + 0.7 * y_ar1[t - 1])
        ) + rng.normal(0.0, 0.7)
    ms_ar1_so = so.tsa.fit_markov_switching(
        y_ar1, k_regimes=2, ar_order=1, switching_variance=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms_ar1_sm = MarkovRegression(
            y_ar1[1:],
            exog=y_ar1[:-1],
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_exog=True,
            switching_variance=False,
        ).fit(disp=False)
    _assert_close(ms_ar1_so["log_likelihood"], ms_ar1_sm.llf, rtol=1e-5, atol=1e-4)
    _assert_close(
        sorted(ms_ar1_so["regime_coefs"][:, 0]),
        sorted(ms_ar1_sm.params[2:4]),
        rtol=1e-4,
        atol=1e-4,
    )
    _assert_close(
        sorted(ms_ar1_so["regime_coefs"][:, 1]),
        sorted(ms_ar1_sm.params[4:6]),
        rtol=1e-4,
        atol=1e-4,
    )

    y_ar2 = np.zeros(t_ms)
    for t in range(2, t_ms):
        if s_reg[t] == 0:
            y_ar2[t] = -1.0 + 0.5 * y_ar2[t - 1] - 0.2 * y_ar2[t - 2] + rng.normal(0.0, 0.6)
        else:
            y_ar2[t] = 2.0 + 0.3 * y_ar2[t - 1] + 0.25 * y_ar2[t - 2] + rng.normal(0.0, 0.6)
    ms_ar2_so = so.tsa.fit_markov_switching(
        y_ar2, k_regimes=2, ar_order=2, switching_variance=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms_ar2_sm = MarkovRegression(
            y_ar2[2:],
            exog=np.column_stack([y_ar2[1:-1], y_ar2[:-2]]),
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_exog=True,
            switching_variance=False,
        ).fit(disp=False)
    _assert_close(ms_ar2_so["log_likelihood"], ms_ar2_sm.llf, rtol=1e-5, atol=1e-4)

    x_ex = rng.normal(size=(t_ms, 1))
    y_ex = np.where(s_reg == 0, -1.0 + 0.5 * x_ex[:, 0], 2.0 + 2.5 * x_ex[:, 0]) + rng.normal(
        0.0, 0.5, size=t_ms
    )
    ms_ex_so = so.tsa.fit_markov_switching(
        y_ex, x=x_ex, k_regimes=2, ar_order=0, switching_variance=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ms_ex_sm = MarkovRegression(
            y_ex,
            exog=x_ex,
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_exog=True,
            switching_variance=False,
        ).fit(disp=False)
    _assert_close(ms_ex_so["log_likelihood"], ms_ex_sm.llf, rtol=1e-5, atol=1e-4)
    _assert_close(
        sorted(ms_ex_so["regime_coefs"][:, 1]), sorted(ms_ex_sm.params[4:6]), rtol=1e-4, atol=1e-4
    )

    s3 = np.zeros(t_ms, dtype=int)
    p3 = np.array([[0.90, 0.05, 0.05], [0.05, 0.90, 0.05], [0.05, 0.05, 0.90]])
    for t in range(1, t_ms):
        s3[t] = rng.choice(3, p=p3[s3[t - 1]])
    y_3r = np.array([-3.0, 0.0, 3.5])[s3] + rng.normal(0.0, 0.6, size=t_ms)
    ms_3r = so.tsa.fit_markov_switching(y_3r, k_regimes=3, ar_order=0, switching_variance=False)
    _assert_close(np.sort(ms_3r["regime_coefs"][:, 0]), [-3.0, 0.0, 3.5], rtol=0.1, atol=0.25)
    _assert_close(ms_3r["smoothed_probs"].sum(axis=1), np.ones(t_ms), rtol=1e-10, atol=1e-10)


def test_garch_sp500_vix_vol_mean_specs_dcc_realized_kernel_bns_and_spa_mcs() -> None:
    r_sp = 100.0 * sp500.load()["Adj Close"].pct_change().dropna().to_numpy(float)[-1500:]
    r_nq = 100.0 * nasdaq.load()["Adj Close"].pct_change().dropna().to_numpy(float)[-1500:]
    ex_nq = r_nq[:, None]
    vix_vals = vix.load().dropna()["vix"].to_numpy(float)

    # 1. `fit_garch` on real `sp500` returns: ARCH(2), Zero, AR(2), ARX(1), HAR, HARX, EWMA, APARCH
    cases: list[tuple[str, dict[str, Any], dict[str, Any], float, float]] = [
        (
            "ARCH(2)",
            {"mean": "Constant", "vol": "ARCH", "p": 2},
            {"mean": "constant", "vol": "arch", "q": 2},
            2e-2,
            5e-4,
        ),
        (
            "Zero-GARCH",
            {"mean": "Zero", "vol": "GARCH", "p": 1, "q": 1},
            {"mean": "zero", "vol": "garch", "p": 1, "q": 1},
            1e-2,
            5e-4,
        ),
        (
            "AR(2)-GARCH",
            {"mean": "AR", "lags": 2, "vol": "GARCH", "p": 1, "q": 1},
            {"mean": "ar", "ar_lags": 2, "vol": "garch", "p": 1, "q": 1},
            0.15,
            2e-3,
        ),
        (
            "ARX(1)-GARCH",
            {"x": ex_nq, "mean": "ARX", "lags": 1, "vol": "GARCH", "p": 1, "q": 1},
            {"mean": "arx", "ar_lags": 1, "exog": ex_nq, "vol": "garch", "p": 1, "q": 1},
            5e-2,
            1e-3,
        ),
        (
            "HAR-GARCH",
            {"mean": "HAR", "lags": [1, 5, 22], "vol": "GARCH", "p": 1, "q": 1},
            {"mean": "har", "har_lags": [1, 5, 22], "vol": "garch", "p": 1, "q": 1},
            5e-2,
            2e-3,
        ),
        (
            "HARX-GARCH",
            {"x": ex_nq, "mean": "HARX", "lags": [1, 5], "vol": "GARCH", "p": 1, "q": 1},
            {"mean": "harx", "har_lags": [1, 5], "exog": ex_nq, "vol": "garch", "p": 1, "q": 1},
            5e-2,
            2e-3,
        ),
    ]
    for label, kw_a, kw_s, ll_tol, p_tol in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r_a = arch_model(r_sp, rescale=False, **kw_a).fit(disp="off")
        r_s = so.tsa.fit_garch(r_sp, **kw_s)
        assert abs(r_s.log_likelihood - r_a.loglikelihood) < ll_tol, f"{label} llf diff"
        _assert_close(r_s.params, r_a.params.values, rtol=2e-2, atol=p_tol, label=label)

    # EWMA (RiskMetrics lambda=0.94) vs arch.univariate.EWMAVariance
    am_ew = ConstantMean(r_sp)
    am_ew.volatility = EWMAVariance(lam=0.94)
    r_ew_a = am_ew.fit(disp="off")
    r_ew_s = so.tsa.fit_garch(r_sp, mean="constant", vol="ewma", ewma_lambda=0.94)
    assert abs(r_ew_s.log_likelihood - r_ew_a.loglikelihood) < 5e-2
    _assert_close(r_ew_s.params[0], r_ew_a.params.values[0], rtol=1e-2, atol=5e-4)

    # APARCH(1,1,1): exact Ding-Granger-Engle recursion & log-likelihood verification on `sp500`
    r_ap = so.tsa.fit_garch(r_sp, mean="constant", vol="aparch", p=1, o=1, q=1)
    mu_ap, om_ap, al_ap, ga_ap, be_ap, de_ap = r_ap.params
    eps_ap = r_sp - mu_ap
    sd_d0 = r_ap.backcast_variance ** (0.5 * de_ap)
    sd_d = np.zeros(len(r_sp))
    for t in range(len(r_sp)):
        shock = (abs(eps_ap[t - 1]) - ga_ap * eps_ap[t - 1]) ** de_ap if t > 0 else sd_d0
        lag_v = sd_d[t - 1] if t > 0 else sd_d0
        sd_d[t] = om_ap + al_ap * shock + be_ap * lag_v
    sig_ap = sd_d ** (1.0 / de_ap)
    _assert_close(
        r_ap.conditional_volatility, sig_ap, rtol=1e-12, atol=1e-12, label="APARCH vol"
    )
    ll_ap_exact = -0.5 * float(
        np.sum(np.log(2.0 * np.pi) + 2.0 * np.log(sig_ap) + (eps_ap / sig_ap) ** 2)
    )
    _assert_close(r_ap.log_likelihood, ll_ap_exact, rtol=1e-12, atol=1e-12, label="APARCH llf")

    # VIX series persistence check via HAR(1,5,22)-GARCH(1,1)
    r_vix = so.tsa.fit_garch(vix_vals, mean="har", har_lags=[1, 5, 22], vol="garch", p=1, q=1)
    assert r_vix.converged and np.isfinite(r_vix.log_likelihood)

    # 2. DCC-GARCH(1,1) exact 2-step Engle (2002) Q_t / R_t recursion & log-likelihood on sp500+nasdaq
    r_pair = np.column_stack([r_sp[-600:], r_nq[-600:]])
    dcc = so.tsa.fit_dcc_garch(r_pair)
    a_dcc, b_dcc = dcc["a"], dcc["b"]
    z_std = np.column_stack([m["standardized_residuals"] for m in dcc["marginals"]])
    t_d, n_d = z_std.shape
    q_bar = (z_std.T @ z_std) / t_d
    _assert_close(dcc["q_bar"], q_bar, rtol=1e-12, atol=1e-12, label="DCC Q_bar")
    q_cur = q_bar.copy()
    r_rec = np.zeros((t_d, n_d, n_d))
    ll_dcc = 0.0
    for t in range(t_d):
        if t > 0:
            q_cur = (
                (1.0 - a_dcc - b_dcc) * q_bar
                + a_dcc * np.outer(z_std[t - 1], z_std[t - 1])
                + b_dcc * q_cur
            )
        d_inv = np.sqrt(np.diag(q_cur))
        rt = q_cur / np.outer(d_inv, d_inv)
        r_rec[t] = rt
        _, logdet = np.linalg.slogdet(rt)
        ll_dcc += -0.5 * (
            logdet + float(z_std[t] @ np.linalg.solve(rt, z_std[t])) - float(z_std[t] @ z_std[t])
        )
    _assert_close(dcc["correlations"], r_rec, rtol=1e-12, atol=1e-12, label="DCC R_t")
    _assert_close(dcc["dcc_log_likelihood"], ll_dcc, rtol=1e-12, atol=1e-12, label="DCC llf")
    _assert_close(
        dcc["total_log_likelihood"],
        sum(m["log_likelihood"] for m in dcc["marginals"]) + ll_dcc,
        rtol=1e-12,
        atol=1e-12,
    )

    # 3. Realized Kernel (Parzen) & BNS Jump Test exact formulas + jump detection power
    rng = np.random.default_rng(123)
    r_hf = rng.normal(0.0, 0.01, size=390)
    h_bw = 5
    rk_so = so.tsa.realized_kernel(r_hf, bandwidth=h_bw)

    def _parzen(x: float) -> float:
        ax = abs(x)
        if ax <= 0.5:
            return 1.0 - 6.0 * ax**2 + 6.0 * ax**3
        if ax <= 1.0:
            return 2.0 * (1.0 - ax) ** 3
        return 0.0

    rk_exact = float(np.sum(r_hf**2)) + 2.0 * sum(
        _parzen(h / (h_bw + 1.0)) * float(np.dot(r_hf[h:], r_hf[:-h])) for h in range(1, h_bw + 1)
    )
    _assert_close(rk_so, rk_exact, rtol=1e-13, atol=1e-13, label="Parzen realized kernel")

    bns = so.tsa.bns_jump_test(r_hf)
    m_hf = len(r_hf)
    mu_43 = (2.0 ** (2.0 / 3.0)) * float(special.gamma(7.0 / 6.0) / special.gamma(0.5))
    tpq_exact = (
        m_hf
        * (mu_43**-3)
        * (m_hf / (m_hf - 2))
        * float(
            np.sum(
                (np.abs(r_hf[2:]) ** (4.0 / 3.0))
                * (np.abs(r_hf[1:-1]) ** (4.0 / 3.0))
                * (np.abs(r_hf[:-2]) ** (4.0 / 3.0))
            )
        )
    )
    theta_bns = (np.pi / 2.0) ** 2 + np.pi - 5.0
    rv_v, bv_v = bns["realized_variance"], bns["bipower_variation"]
    z_exact = (1.0 - bv_v / rv_v) / np.sqrt(theta_bns * max(1.0, tpq_exact / (bv_v**2)) / m_hf)
    _assert_close(bns["tripower_quarticity"], tpq_exact, rtol=1e-12, atol=1e-15, label="BNS TPQ")
    _assert_close(bns["z_statistic"], z_exact, rtol=1e-12, atol=1e-12, label="BNS Z-stat")
    assert bns["p_value"] > 0.05

    r_jmp = r_hf.copy()
    r_jmp[195] += 0.12
    bns_jmp = so.tsa.bns_jump_test(r_jmp)
    assert bns_jmp["z_statistic"] > 5.0 and bns_jmp["p_value"] < 1e-6
    assert bns_jmp["jump_component"] > 0.01

    # 4. SPA (`studentized=False`) & MCS (`stat="max"`) vs `arch.bootstrap.{SPA,MCS}`
    bench = rng.normal(1.0, 0.5, size=250)
    models = np.column_stack(
        [
            rng.normal(0.65, 0.5, size=250),
            rng.normal(1.02, 0.5, size=250),
            rng.normal(1.30, 0.5, size=250),
        ]
    )
    spa_so = so.tsa.spa_test(
        bench, models, avg_block_len=5.0, n_boot=1000, studentized=False, seed=42
    )
    spa_ar = SPA(
        bench, models, block_size=5, reps=1000, bootstrap="stationary", studentize=False, seed=42
    )
    spa_ar.compute()
    assert spa_so["best_model_index"] == 0
    assert spa_so["p_consistent"] < 0.01 and float(spa_ar.pvalues["consistent"]) < 0.01
    assert spa_so["p_lower"] <= spa_so["p_consistent"] <= spa_so["p_upper"] + 1e-12

    losses = np.column_stack([bench, models])
    mcs_so = so.tsa.model_confidence_set(
        losses, alpha=0.05, avg_block_len=5.0, n_boot=1000, stat="max", seed=42
    )
    mcs_ar = MCS(
        losses, size=0.05, block_size=5, reps=1000, bootstrap="stationary", method="max", seed=42
    )
    mcs_ar.compute()
    assert set(mcs_so["included"].tolist()) == set(mcs_ar.included)
    assert 1 in mcs_so["included"].tolist()
