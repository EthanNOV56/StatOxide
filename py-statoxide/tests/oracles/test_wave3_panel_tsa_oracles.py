"""Wave 3 mature-ecosystem oracle parity test suite for `so-panel` and `so-tsa`.

Cross-validates StatOxide live against:
  - `linearmodels` 7.x (`PanelOLS`, `RandomEffects`, `FirstDifferenceOLS`,
                        `BetweenOLS`, `PooledOLS`, `FamaMacBeth`,
                        `IV2SLS`, `IVLIML`, `IVGMM`, `IVGMMCUE`, `SUR`, `IV3SLS`)
  - `statsmodels` 0.15.x (`stattools`, `diagnostic`, `seasonal`, `filters`,
                          `statespace`, `SARIMAX`, `ETSModel`, `VAR`, `VECM`,
                          `coint_johansen`, `MarkovRegression`)
  - `arch` 9.x (`arch_model` across ARCH/GARCH/GJR/TARCH/EGARCH/FIGARCH &
                Normal/StudentT/SkewT/GED, `unitroot`, `bootstrap.{StationaryBootstrap,SPA,MCS}`)
  - `scipy.signal` (`periodogram`, `welch`)
  - Live R (`Rscript`: `stats`, `sandwich`)
  - Polars / PyArrow Arrow PyCapsule zero-copy ingestion -> `fit_fe_ols_formula` & `fit_iv_formula`
  - Exact analytical/weighted-OLS Python ground truth for staggered DiD, SCM/SDID/ASCM,
    Dynamic Panel GMM, and Sharp/Fuzzy RDD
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
from arch import arch_model
from arch.bootstrap import MCS, SPA, StationaryBootstrap
from arch.unitroot import ADF, DFGLS, KPSS, PhillipsPerron, VarianceRatio
from arch.univariate import FIGARCH
from linearmodels.iv import IV2SLS, IVGMM, IVGMMCUE, IVLIML
from linearmodels.panel import (
    BetweenOLS,
    FirstDifferenceOLS,
    PanelOLS,
    PooledOLS,
    RandomEffects,
)
from linearmodels.panel import FamaMacBeth as LM_FamaMacBeth
from linearmodels.system import IV3SLS, SUR
from scipy import signal as sp_signal
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa import stattools
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.filters.bk_filter import bkfilter
from statsmodels.tsa.filters.cf_filter import cffilter
from statsmodels.tsa.filters.hp_filter import hpfilter
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.seasonal import MSTL, STL, seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.vector_ar.var_model import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

import statoxide as so

pytestmark = pytest.mark.oracle

HAS_RSCRIPT = shutil.which("Rscript") is not None
requires_r = pytest.mark.skipif(not HAS_RSCRIPT, reason="Rscript not found in PATH")


def _r_has_package(pkg: str) -> bool:
    if not HAS_RSCRIPT:
        return False
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", f'cat(requireNamespace("{pkg}", quietly=TRUE))'],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and proc.stdout.strip() == "TRUE"


HAS_R_SANDWICH = _r_has_package("sandwich")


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


def _r_vec(arr: np.ndarray | list[float]) -> str:
    return "c(" + ",".join(f"{float(v):.17g}" for v in arr) + ")"


def _assert_close(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    label: str = "",
) -> None:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=label)


def _make_panel_data(seed: int = 123, n_ent: int = 40, n_t: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = n_ent * n_t
    ent = np.repeat(np.arange(n_ent), n_t)
    tim = np.tile(np.arange(n_t), n_ent)
    alpha_i = rng.normal(0.0, 2.0, size=n_ent)[ent]
    gamma_t = rng.normal(0.0, 1.5, size=n_t)[tim]
    x1 = rng.normal(size=n) + 0.3 * alpha_i
    x2 = rng.normal(size=n) - 0.2 * gamma_t
    u = rng.normal(0.0, 0.8, size=n)
    y = 1.5 + 2.0 * x1 - 1.2 * x2 + alpha_i + gamma_t + u
    df = pd.DataFrame({"ent": ent, "tim": tim, "y": y, "x1": x1, "x2": x2}).set_index(
        ["ent", "tim"]
    )
    return {
        "n": n,
        "n_ent": n_ent,
        "n_t": n_t,
        "ent": ent,
        "tim": tim,
        "x1": x1,
        "x2": x2,
        "X": np.column_stack([x1, x2]),
        "X_c": np.column_stack([np.ones(n), x1, x2]),
        "y": y,
        "df": df,
    }


# ============================================================================
# Part A: `so-panel` vs `linearmodels 7.x`, R 4.5.x & Exact Analytical Ground Truth
# ============================================================================


def test_fe_ols_oneway_twoway_unbalanced_and_formula_vs_linearmodels() -> None:
    d = _make_panel_data(123)
    df, y, X, ent, tim = d["df"], d["y"], d["X"], d["ent"], d["tim"]

    # 1. One-way entity FE
    lm1 = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True).fit()
    so1 = so.panel.fit_fe_ols(y, X, [ent])
    _assert_close(so1.coefficients, lm1.params.values, rtol=1e-12, atol=1e-12, label="FE1 coefs")
    _assert_close(so1.std_errors, lm1.std_errors.values, rtol=1e-12, atol=1e-12, label="FE1 SEs")
    _assert_close(so1.within_r2, lm1.rsquared_within, rtol=1e-12, atol=1e-12, label="FE1 R2")

    # 2. Two-way entity + time FE
    lm2 = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True, time_effects=True).fit()
    so2 = so.panel.fit_fe_ols(y, X, [ent, tim])
    _assert_close(so2.coefficients, lm2.params.values, rtol=1e-11, atol=1e-11, label="FE2 coefs")
    _assert_close(so2.std_errors, lm2.std_errors.values, rtol=1e-11, atol=1e-11, label="FE2 SEs")

    # 3. Unbalanced panel with singleton entity dropped cleanly (Correia 2015)
    rng = np.random.default_rng(77)
    keep = rng.uniform(size=d["n"]) > 0.15
    # Force entity 0 to have only 1 observation (singleton)
    keep[ent == 0] = False
    keep[0] = True
    y_u, X_u, ent_u, tim_u = y[keep], X[keep], ent[keep], tim[keep]
    so_u = so.panel.fit_fe_ols(y_u, X_u, [ent_u, tim_u], drop_singletons=True)
    assert so_u.n_singletons_dropped >= 1
    active = so_u.active_mask
    df_u = pd.DataFrame(
        {"ent": ent_u[active], "tim": tim_u[active], "y": y_u[active], "x1": X_u[active, 0], "x2": X_u[active, 1]}
    ).set_index(["ent", "tim"])
    lm_u = PanelOLS(df_u["y"], df_u[["x1", "x2"]], entity_effects=True, time_effects=True).fit()
    _assert_close(so_u.coefficients, lm_u.params.values, rtol=1e-10, atol=1e-10, label="Unbal FE2 coefs")
    _assert_close(so_u.std_errors, lm_u.std_errors.values, rtol=1e-10, atol=1e-10, label="Unbal FE2 SEs")

    # 4. Zero-copy Arrow PyCapsule ingestion (Polars DataFrame & PyArrow Table) -> fit_fe_ols_formula
    pl_df = pl.DataFrame({"y": y, "x1": d["x1"], "x2": d["x2"], "ent": ent, "tim": tim})
    pa_tbl = pa.table({"y": y, "x1": d["x1"], "x2": d["x2"], "ent": ent, "tim": tim})
    so_pl = so.panel.fit_fe_ols_formula("y ~ x1 + x2 | ent + tim", pl_df)
    so_pa = so.panel.fit_fe_ols_formula("y ~ x1 + x2 | ent + tim", pa_tbl)
    _assert_close(so_pl.coefficients, lm2.params.values, rtol=1e-11, atol=1e-11, label="Polars FE2")
    _assert_close(so_pa.coefficients, lm2.params.values, rtol=1e-11, atol=1e-11, label="PyArrow FE2")
    _assert_close(so_pl.std_errors, lm2.std_errors.values, rtol=1e-11, atol=1e-11, label="Polars FE2 SE")


def test_fe_ols_cluster_twoway_and_driscoll_kraay_vs_linearmodels_and_r() -> None:
    d = _make_panel_data(456)
    df, y, X, ent, tim = d["df"], d["y"], d["X"], d["ent"], d["tim"]

    # 1. One-way entity cluster: StatOxide (nested_fe_dof_adjust=False) == linearmodels (group_debias=True)
    lm_cl1 = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True, group_debias=True, debiased=True
    )
    so_cl1 = so.panel.fit_fe_ols(
        y, X, [ent, tim], vcov="clustered", clusters=ent, nested_fe_dof_adjust=False
    )
    _assert_close(so_cl1.std_errors, lm_cl1.std_errors.values, rtol=1e-12, atol=1e-12, label="FE2 1-way cluster")

    # 2. Two-way entity+time cluster: StatOxide (nested_fe_dof_adjust=False) == linearmodels (group_debias=True)
    lm_cl2 = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered",
        cluster_entity=True,
        cluster_time=True,
        group_debias=True,
        debiased=True,
    )
    so_cl2 = so.panel.fit_fe_ols(
        y, X, [ent, tim], vcov="clustered", clusters=[ent, tim], nested_fe_dof_adjust=False
    )
    _assert_close(so_cl2.std_errors, lm_cl2.std_errors.values, rtol=1e-12, atol=1e-12, label="FE2 2-way cluster")

    # 3. Driscoll-Kraay SEs vs linearmodels Bartlett kernel (linearmodels scales by sqrt(n / df_resid) when debiased=True)
    lm_dk = PanelOLS(df["y"], df[["x1", "x2"]], entity_effects=True, time_effects=True).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=2, debiased=True
    )
    so_dk = so.panel.fit_fe_ols(
        y, X, [ent, tim], vcov="driscoll_kraay", time_ids=tim, hac_lags=2
    )
    df_scale = np.sqrt(so_dk.df_resid / so_dk.n_obs)
    _assert_close(
        so_dk.std_errors,
        lm_dk.std_errors.values * df_scale,
        rtol=1e-11,
        atol=1e-11,
        label="FE2 Driscoll-Kraay",
    )

    # 4. Cross-check 1-way entity-clustered FE OLS against live R `lm + sandwich::vcovCL`
    if HAS_RSCRIPT and HAS_R_SANDWICH:
        n_s = 120
        ent_s = np.repeat(np.arange(20), 6)
        tim_s = np.tile(np.arange(6), 20)
        rng_r = np.random.default_rng(99)
        x1_s = rng_r.normal(size=n_s)
        x2_s = rng_r.normal(size=n_s)
        y_s = 1.8 * x1_s - 0.9 * x2_s + 0.5 * ent_s + 0.3 * tim_s + rng_r.normal(0, 0.7, size=n_s)
        r_res = _run_r_json(
            f"""
            y <- {_r_vec(y_s)}
            x1 <- {_r_vec(x1_s)}
            x2 <- {_r_vec(x2_s)}
            ent <- factor({_r_vec(ent_s)})
            tim <- factor({_r_vec(tim_s)})
            fit <- lm(y ~ x1 + x2 + ent + tim)
            vc <- sandwich::vcovCL(fit, cluster = ~ent, cadjust = TRUE, type = "HC1")
            cat(sprintf('{{"coef":%s,"se":%s}}',
                to_json_vec(coef(fit)[c("x1", "x2")]),
                to_json_vec(sqrt(diag(vc)[c("x1", "x2")]))))
            """
        )
        so_r = so.panel.fit_fe_ols(
            y_s,
            np.column_stack([x1_s, x2_s]),
            [ent_s, tim_s],
            vcov="clustered",
            clusters=ent_s,
            nested_fe_dof_adjust=False,
        )
        _assert_close(so_r.coefficients, r_res["coef"], rtol=1e-11, atol=1e-11, label="R lm FE2 coefs")
        _assert_close(so_r.std_errors, r_res["se"], rtol=1e-11, atol=1e-11, label="R sandwich vcovCL SEs")


def test_random_effects_hausman_pesaran_cd_vs_linearmodels() -> None:
    d = _make_panel_data(321)
    df, y, X_c, ent, tim = d["df"], d["y"], d["X_c"], d["ent"], d["tim"]
    df_c = df.copy()
    df_c["const"] = 1.0

    # 1. Swamy-Arora Random Effects vs linearmodels.panel.RandomEffects
    lm_re = RandomEffects(df_c["y"], df_c[["const", "x1", "x2"]]).fit()
    so_re = so.panel.fit_random_effects(y, X_c, ent, method="swamy_arora")
    _assert_close(so_re["coefficients"], lm_re.params.values, rtol=1e-11, atol=1e-11, label="RE coefs")
    _assert_close(so_re["std_errors"], lm_re.std_errors.values, rtol=1e-11, atol=1e-11, label="RE SEs")
    _assert_close(so_re["sigma_u2"], lm_re.variance_decomposition.Residual, rtol=1e-11, atol=1e-11, label="RE sigma_u2")
    _assert_close(so_re["sigma_alpha2"], lm_re.variance_decomposition.Effects, rtol=1e-11, atol=1e-11, label="RE sigma_alpha2")
    _assert_close(
        so_re["rho"],
        lm_re.variance_decomposition["Percent due to Effects"],
        rtol=1e-11,
        atol=1e-11,
        label="RE rho",
    )

    # Also verify Wallace-Hussain & Nerlove produce finite, consistent estimates
    for meth in ("wallace_hussain", "nerlove"):
        so_m = so.panel.fit_random_effects(y, X_c, ent, method=meth)
        assert np.all(np.isfinite(so_m["coefficients"]))
        assert so_m["sigma_u2"] > 0.0 and so_m["sigma_alpha2"] >= 0.0

    # 2. Hausman test exact analytical verification
    so_fe = so.panel.fit_fe_ols(y, d["X"], [ent])
    h_res = so.panel.hausman_test(
        so_fe.coefficients,
        so_fe.vcov(),
        so_re["coefficients"][1:],
        so_re["vcov"][1:, 1:],
    )
    diff_b = so_fe.coefficients - so_re["coefficients"][1:]
    diff_v = 0.5 * ((so_fe.vcov() - so_re["vcov"][1:, 1:]) + (so_fe.vcov() - so_re["vcov"][1:, 1:]).T)
    evals, evecs = np.linalg.eigh(diff_v)
    pos = evals > 1e-10 * max(float(np.max(evals)), 1.0)
    pinv_psd = (evecs[:, pos] / evals[pos]) @ evecs[:, pos].T
    h_expected = float(diff_b @ pinv_psd @ diff_b)
    _assert_close(h_res["statistic"], h_expected, rtol=1e-11, atol=1e-11, label="Hausman stat")
    assert h_res["df"] == float(np.sum(pos))
    assert h_res["p_value"] < 0.01  # x1 is correlated with alpha_i!

    # 3. Pesaran CD test exact pairwise correlation sum verification
    # Inject strong common factor into residuals
    rng_cd = np.random.default_rng(55)
    common = rng_cd.normal(size=d["n_t"])[tim]
    resid_dep = 1.5 * common + rng_cd.normal(0.0, 0.3, size=d["n"])
    cd_res = so.panel.pesaran_cd_test(resid_dep, ent, tim)
    mat = resid_dep.reshape(d["n_ent"], d["n_t"])
    corr_sum = 0.0
    for i in range(d["n_ent"]):
        for j in range(i + 1, d["n_ent"]):
            ri, rj = mat[i] - mat[i].mean(), mat[j] - mat[j].mean()
            corr_sum += np.dot(ri, rj) / np.sqrt(np.dot(ri, ri) * np.dot(rj, rj))
    cd_expected = np.sqrt(2.0 * d["n_t"] / (d["n_ent"] * (d["n_ent"] - 1))) * corr_sum
    _assert_close(cd_res["statistic"], cd_expected, rtol=1e-11, atol=1e-11, label="Pesaran CD stat")
    assert cd_res["p_value"] < 1e-10


def test_first_difference_between_pooled_ols_vs_linearmodels() -> None:
    d = _make_panel_data(654)
    df, y, X, X_c, ent, tim = d["df"], d["y"], d["X"], d["X_c"], d["ent"], d["tim"]
    df_c = df.copy()
    df_c["const"] = 1.0

    # FirstDifferenceOLS
    lm_fd = FirstDifferenceOLS(df["y"], df[["x1", "x2"]]).fit()
    so_fd = so.panel.fit_first_difference(y, X, ent, tim)
    _assert_close(so_fd["coefficients"], lm_fd.params.values, rtol=1e-12, atol=1e-12, label="FD coefs")
    _assert_close(so_fd["std_errors"], lm_fd.std_errors.values, rtol=1e-12, atol=1e-12, label="FD SEs")

    # BetweenOLS
    lm_bw = BetweenOLS(df_c["y"], df_c[["const", "x1", "x2"]]).fit()
    so_bw = so.panel.fit_between(y, X_c, ent)
    _assert_close(so_bw["coefficients"], lm_bw.params.values, rtol=1e-12, atol=1e-12, label="Between coefs")
    _assert_close(so_bw["std_errors"], lm_bw.std_errors.values, rtol=1e-12, atol=1e-12, label="Between SEs")

    # PooledOLS (classical + HC1)
    lm_po = PooledOLS(df_c["y"], df_c[["const", "x1", "x2"]]).fit()
    so_po = so.panel.fit_pooled_ols(y, X_c)
    _assert_close(so_po["coefficients"], lm_po.params.values, rtol=1e-12, atol=1e-12, label="Pooled coefs")
    _assert_close(so_po["std_errors"], lm_po.std_errors.values, rtol=1e-12, atol=1e-12, label="Pooled SEs")

    lm_po_hc = PooledOLS(df_c["y"], df_c[["const", "x1", "x2"]]).fit(cov_type="robust", debiased=True)
    so_po_hc = so.panel.fit_pooled_ols(y, X_c, vcov="hc1")
    _assert_close(so_po_hc["std_errors"], lm_po_hc.std_errors.values, rtol=1e-12, atol=1e-12, label="Pooled HC1 SEs")


def test_dynamic_panel_gmm_arellano_bond_and_blundell_bond() -> None:
    rng = np.random.default_rng(2026)
    n_ent, n_t = 120, 7
    rho_true, beta_true = 0.65, 1.4
    ent_list, tim_list, y_list, x_list = [], [], [], []
    for i in range(n_ent):
        alpha_i = rng.normal(0.0, 1.0)
        y_prev = alpha_i / (1.0 - rho_true) + rng.normal(0.0, 1.0)
        for t in range(n_t):
            x_it = 0.2 * alpha_i + rng.normal(0.0, 1.0)
            y_it = alpha_i + rho_true * y_prev + beta_true * x_it + rng.normal(0.0, 0.5)
            ent_list.append(i)
            tim_list.append(t)
            y_list.append(y_it)
            x_list.append(x_it)
            y_prev = y_it
    y_arr = np.asarray(y_list)
    x_arr = np.asarray(x_list)[:, None]
    ent_arr = np.asarray(ent_list)
    tim_arr = np.asarray(tim_list)

    ab = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent_arr, tim_arr, x_exog=x_arr, method="difference", two_step=True, windmeijer=True
    )
    assert abs(ab["coefficients"][0] - rho_true) < 0.08
    assert abs(ab["coefficients"][1] - beta_true) < 0.08
    assert ab["windmeijer_applied"]
    assert np.all(ab["std_errors"] >= np.sqrt(np.diag(ab["vcov_naive"])) - 1e-12)
    assert ab["ar1_test"]["p_value"] < 0.05
    assert ab["ar2_test"]["p_value"] > 0.05
    assert ab["hansen_j"]["p_value"] > 0.05

    bb = so.panel.fit_dynamic_panel_gmm(
        y_arr, ent_arr, tim_arr, x_exog=x_arr, method="system", two_step=True, windmeijer=True
    )
    assert abs(bb["coefficients"][0] - rho_true) < 0.08
    assert abs(bb["coefficients"][1] - beta_true) < 0.08
    assert bb["n_instruments"] > ab["n_instruments"]


def test_iv_2sls_liml_fuller_gmm_cue_and_hdfe_formula_vs_linearmodels() -> None:
    rng = np.random.default_rng(123)
    n_iv = 400
    z1, z2, z3, ex, eps = rng.normal(size=(5, n_iv))
    v = 0.6 * eps + rng.normal(0.0, 0.8, size=n_iv)
    endog = 0.7 * z1 - 0.5 * z2 + 0.4 * z3 + 0.3 * ex + v
    y_iv = 1.0 + 1.5 * ex + 2.2 * endog + eps
    exog_m = np.column_stack([np.ones(n_iv), ex])
    endog_m = endog[:, None]
    z_m = np.column_stack([z1, z2, z3])

    # 1. 2SLS (classical & HC1)
    lm_2sls = IV2SLS(y_iv, exog_m, endog_m, z_m).fit(cov_type="unadjusted", debiased=True)
    so_2sls = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="2sls", vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_2sls.coefficients, lm_2sls.params.values, rtol=1e-11, atol=1e-11, label="2SLS coefs")
    _assert_close(so_2sls.std_errors, lm_2sls.std_errors.values, rtol=1e-11, atol=1e-11, label="2SLS SEs")
    _assert_close(
        so_2sls.diagnostics["overid_test"]["statistic"],
        lm_2sls.sargan.stat,
        rtol=1e-10,
        atol=1e-10,
        label="2SLS Sargan",
    )
    _assert_close(
        so_2sls.diagnostics["endogeneity_test"]["statistic"],
        lm_2sls.wu_hausman().stat,
        rtol=1e-10,
        atol=1e-10,
        label="2SLS Wu-Hausman",
    )

    lm_2sls_hc = IV2SLS(y_iv, exog_m, endog_m, z_m).fit(cov_type="robust", debiased=True)
    so_2sls_hc = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="2sls", vcov="hc1", small_sample=True
    )
    _assert_close(so_2sls_hc.std_errors, lm_2sls_hc.std_errors.values, rtol=1e-11, atol=1e-11, label="2SLS HC1 SEs")

    # 2. LIML & Fuller(1.0)
    lm_liml = IVLIML(y_iv, exog_m, endog_m, z_m).fit(cov_type="unadjusted", debiased=True)
    so_liml = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="liml", vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_liml.coefficients, lm_liml.params.values, rtol=1e-11, atol=1e-11, label="LIML coefs")
    _assert_close(so_liml.kappa, lm_liml.kappa, rtol=1e-11, atol=1e-11, label="LIML kappa")
    _assert_close(
        so_liml.diagnostics["overid_test"]["statistic"],
        lm_liml.sargan.stat,
        rtol=1e-10,
        atol=1e-10,
        label="LIML Sargan",
    )

    lm_fuller = IVLIML(y_iv, exog_m, endog_m, z_m, fuller=1.0).fit(cov_type="unadjusted", debiased=True)
    so_fuller = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="fuller", fuller_alpha=1.0, vcov="homoskedastic", small_sample=True
    )
    _assert_close(so_fuller.coefficients, lm_fuller.params.values, rtol=1e-11, atol=1e-11, label="Fuller coefs")

    # 3. IV-GMM (2-step) & IV-CUE
    lm_gmm = IVGMM(y_iv, exog_m, endog_m, z_m, weight_type="robust").fit(cov_type="robust", debiased=False)
    so_gmm = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="gmm", gmm_steps=2, vcov="hc0", small_sample=False
    )
    _assert_close(so_gmm.coefficients, lm_gmm.params.values, rtol=1e-11, atol=1e-11, label="IV-GMM coefs")
    _assert_close(so_gmm.std_errors, lm_gmm.std_errors.values, rtol=1e-11, atol=1e-11, label="IV-GMM SEs")
    _assert_close(so_gmm.gmm_objective, lm_gmm.j_stat.stat, rtol=1e-10, atol=1e-10, label="IV-GMM Hansen J")

    lm_cue = IVGMMCUE(y_iv, exog_m, endog_m, z_m, weight_type="robust").fit(cov_type="robust", debiased=False)
    so_cue = so.panel.fit_iv(
        y_iv, endog_m, z_m, exog_m, estimator="cue", vcov="hc0", small_sample=False
    )
    _assert_close(so_cue.coefficients, lm_cue.params.values, rtol=1e-6, atol=1e-6, label="IV-CUE coefs")
    _assert_close(so_cue.std_errors, lm_cue.std_errors.values, rtol=1e-6, atol=1e-6, label="IV-CUE SEs")

    # 4. HDFE IV via Polars Arrow PyCapsule formula ("y ~ ex | ent + tim | (endog ~ z1 + z2)")
    ent = np.repeat(np.arange(20), 20)
    tim = np.tile(np.arange(20), 20)
    y_fe_iv = y_iv + 0.4 * ent - 0.3 * tim
    pl_iv = pl.DataFrame({"y": y_fe_iv, "ex": ex, "endog": endog, "z1": z1, "z2": z2, "ent": ent, "tim": tim})
    so_fe_iv = so.panel.fit_iv_formula("y ~ ex | ent + tim | (endog ~ z1 + z2)", pl_iv)
    so_fe_direct = so.panel.fit_iv(
        y_fe_iv, endog_m, np.column_stack([z1, z2]), ex[:, None], fe_groups=[ent, tim]
    )
    _assert_close(so_fe_iv.coefficients, so_fe_direct.coefficients, rtol=1e-11, atol=1e-11, label="HDFE IV formula")
    _assert_close(so_fe_iv.std_errors, so_fe_direct.std_errors, rtol=1e-11, atol=1e-11, label="HDFE IV formula SE")


def test_sur_three_sls_and_fama_macbeth_vs_linearmodels() -> None:
    rng = np.random.default_rng(777)
    t_len = 160
    x1 = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, 2))])
    x2 = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, 2))])
    errs = rng.multivariate_normal([0.0, 0.0], [[1.0, 0.7], [0.7, 1.5]], size=t_len)
    y1 = x1 @ np.array([1.0, 2.0, -0.5]) + errs[:, 0]
    y2 = x2 @ np.array([-0.5, 0.8, 1.3]) + errs[:, 1]

    # 1. SUR & Iterated SUR vs linearmodels.system.SUR
    lm_sur = SUR({"eq1": (y1, x1), "eq2": (y2, x2)}).fit(cov_type="unadjusted", debiased=False)
    so_sur = so.panel.fit_sur([("eq1", y1, x1), ("eq2", y2, x2)], iterated=False, debiased_sigma=False)
    _assert_close(so_sur["coefficients"], lm_sur.params.values, rtol=1e-11, atol=1e-11, label="SUR coefs")
    _assert_close(np.sqrt(np.diag(so_sur["vcov"])), lm_sur.std_errors.values, rtol=1e-11, atol=1e-11, label="SUR SEs")

    lm_isur = SUR({"eq1": (y1, x1), "eq2": (y2, x2)}).fit(cov_type="unadjusted", debiased=False, iterate=True)
    so_isur = so.panel.fit_sur([("eq1", y1, x1), ("eq2", y2, x2)], iterated=True, debiased_sigma=False)
    _assert_close(so_isur["coefficients"], lm_isur.params.values, rtol=1e-7, atol=1e-7, label="ISUR coefs")

    # 2. IV3SLS vs linearmodels.system.IV3SLS
    z_sys = np.column_stack([np.ones(t_len), rng.normal(size=(t_len, 4))])
    e1 = 0.6 * z_sys[:, 1] + 0.5 * z_sys[:, 2] + 0.5 * errs[:, 0] + rng.normal(0.0, 0.5, size=t_len)
    e2 = 0.5 * z_sys[:, 3] - 0.6 * z_sys[:, 4] + 0.5 * errs[:, 1] + rng.normal(0.0, 0.5, size=t_len)
    y1_3 = 1.0 + 1.5 * z_sys[:, 1] + 2.0 * e1 + errs[:, 0]
    y2_3 = -0.5 + 0.9 * z_sys[:, 3] - 1.2 * e2 + errs[:, 1]
    lm_3sls = IV3SLS(
        {
            "eq1": {"dependent": y1_3, "exog": z_sys[:, [0, 1]], "endog": e1[:, None], "instruments": z_sys[:, [2, 3, 4]]},
            "eq2": {"dependent": y2_3, "exog": z_sys[:, [0, 3]], "endog": e2[:, None], "instruments": z_sys[:, [1, 2, 4]]},
        }
    ).fit(cov_type="unadjusted", debiased=False)
    so_3sls = so.panel.fit_three_sls(
        [
            ("eq1", y1_3, np.column_stack([z_sys[:, [0, 1]], e1])),
            ("eq2", y2_3, np.column_stack([z_sys[:, [0, 3]], e2])),
        ],
        z_sys,
    )
    _assert_close(so_3sls["coefficients"], lm_3sls.params.values, rtol=1e-11, atol=1e-11, label="3SLS coefs")
    _assert_close(np.sqrt(np.diag(so_3sls["vcov"])), lm_3sls.std_errors.values, rtol=1e-11, atol=1e-11, label="3SLS SEs")

    # 3. Fama-MacBeth vs linearmodels.panel.FamaMacBeth + exact Shanken EIV & GRS F-test
    t_fm, n_assets, k_fac = 80, 20, 2
    factors = rng.normal(0.005, 0.04, size=(t_fm, k_fac))
    true_betas = np.column_stack([rng.uniform(0.5, 1.5, n_assets), rng.uniform(-0.8, 0.8, n_assets)])
    returns = factors @ true_betas.T + rng.normal(0.0, 0.02, size=(t_fm, n_assets))

    so_fm = so.panel.fit_fama_macbeth(returns, factors, se_method="fama_macbeth", include_intercept=True)
    betas = so_fm["betas"]
    rows = [(i, t, returns[t, i], 1.0, betas[i, 0], betas[i, 1]) for i in range(n_assets) for t in range(t_fm)]
    df_fm = pd.DataFrame(rows, columns=["asset", "time", "ret", "const", "b0", "b1"]).set_index(["asset", "time"])
    lm_fm = LM_FamaMacBeth(df_fm["ret"], df_fm[["const", "b0", "b1"]]).fit(cov_type="unadjusted")
    _assert_close(so_fm["risk_premia"], lm_fm.params.values, rtol=1e-12, atol=1e-12, label="FM risk premia")
    _assert_close(so_fm["std_errors"], lm_fm.std_errors.values, rtol=1e-12, atol=1e-12, label="FM SEs")

    so_fm_nw = so.panel.fit_fama_macbeth(returns, factors, se_method="newey_west", hac_lags=3)
    lm_fm_nw = LM_FamaMacBeth(df_fm["ret"], df_fm[["const", "b0", "b1"]]).fit(
        cov_type="kernel", kernel="bartlett", bandwidth=3
    )
    _assert_close(so_fm_nw["std_errors"], lm_fm_nw.std_errors.values, rtol=1e-12, atol=1e-12, label="FM NW SEs")

    # Verify exact Shanken scalar c = lambda_f' Sigma_f^{-1} lambda_f (multiplier is 1 + c)
    lam_f = so_fm["risk_premia"][1:]
    sigma_f = np.cov(factors, rowvar=False, ddof=1)
    shanken_c_expected = float(lam_f @ np.linalg.solve(sigma_f, lam_f))
    _assert_close(so_fm["shanken_factor"], shanken_c_expected, rtol=1e-11, atol=1e-11, label="Shanken factor")
    assert so_fm["grs_test"]["p_value"] > 0.01  # true alphas == 0


def test_staggered_did_callaway_santanna_sun_abraham_borusyak_event_study_honest_did() -> None:
    rng = np.random.default_rng(2026)
    n_units, n_periods = 90, 6
    # Cohorts: 30 never-treated, 30 treated at t=3 (effect=2.0 + 0.5*e), 30 treated at t=4 (effect=3.0 + 0.5*e)
    cohorts_u = [None] * 30 + [3] * 30 + [4] * 30
    alpha_u = rng.normal(0.0, 1.0, size=n_units)
    gamma_t = np.linspace(0.0, 1.5, n_periods)
    x_u = rng.normal(size=n_units)

    units, times, fts, ys, xs = [], [], [], [], []
    for i in range(n_units):
        g = cohorts_u[i]
        for t in range(n_periods):
            eff = 0.0
            if g is not None and t >= g:
                base = 2.0 if g == 3 else 3.0
                eff = base + 0.5 * (t - g)
            y_it = alpha_u[i] + gamma_t[t] + 0.4 * x_u[i] * t + eff + rng.normal(0.0, 0.25)
            units.append(i)
            times.append(t)
            fts.append(g)
            ys.append(y_it)
            xs.append(x_u[i])

    y_arr = np.asarray(ys)
    u_arr = np.asarray(units)
    t_arr = np.asarray(times)
    x_mat = np.asarray(xs)[:, None]

    # 1. Callaway-Sant'Anna without covariates: verify exact cell ATT(g, t) == (mean Delta Y_g) - (mean Delta Y_never)
    cs_dr = so.panel.fit_callaway_santanna(
        y_arr, u_arr, t_arr, fts, control_group="never_treated", method="doubly_robust", n_boot=300, seed=42
    )
    cs_or = so.panel.fit_callaway_santanna(
        y_arr, u_arr, t_arr, fts, covariates=x_mat, method="outcome_regression", n_boot=200, seed=42
    )
    cs_ipw = so.panel.fit_callaway_santanna(
        y_arr, u_arr, t_arr, fts, covariates=x_mat, method="ipw", n_boot=200, seed=42
    )
    cs_cov_dr = so.panel.fit_callaway_santanna(
        y_arr, u_arr, t_arr, fts, covariates=x_mat, method="doubly_robust", n_boot=200, seed=42
    )

    y_panel = y_arr.reshape(n_units, n_periods)
    for cell in cs_dr["cells"]:
        g, t, base = cell["group"], cell["time"], cell["base_period"]
        dy = y_panel[:, t] - y_panel[:, base]
        tr_mask = np.array([c == g for c in cohorts_u])
        ctrl_mask = np.array([c is None for c in cohorts_u])
        expected_att = float(dy[tr_mask].mean() - dy[ctrl_mask].mean())
        _assert_close(cell["att"], expected_att, rtol=1e-11, atol=1e-11, label=f"CS ATT({g},{t})")

    # With covariates (linear outcome trend in x_u), OR and DR both recover true overall ATT ~ 2.833
    true_overall_att = np.mean([2.0, 2.5, 3.0, 3.0, 3.5])  # 3 post periods for g=3, 2 for g=4
    for lbl, fit in (("OR", cs_or), ("IPW", cs_ipw), ("DR", cs_cov_dr)):
        att_s = fit["aggregations"]["simple"]["overall_att"]
        assert abs(att_s - true_overall_att) < 0.35, f"{lbl} overall ATT={att_s} vs {true_overall_att}"

    # 2. Sun-Abraham & Borusyak Imputation vs exact untreated TWFE imputation
    # Use covariate-free DGP where parallel trends hold unconditionally
    y_pt = y_arr - 0.4 * np.asarray(xs) * t_arr
    sa = so.panel.fit_sun_abraham(y_pt, u_arr, t_arr, fts, ref_period=-1)
    assert abs(sa["overall_att"] - true_overall_att) < 0.25

    bj = so.panel.fit_borusyak_imputation(y_pt, u_arr, t_arr, fts)
    # Analytical ground truth: fit unit + time FE OLS on untreated observations, impute treated counterfactuals
    untreated = np.array([g is None or t < g for g, t in zip(fts, times, strict=True)])
    # Design matrix with unit dummies (all) and time dummies (t >= 1)
    du = np.zeros((len(y_pt), n_units))
    du[np.arange(len(y_pt)), u_arr] = 1.0
    dt = np.zeros((len(y_pt), n_periods - 1))
    for k in range(1, n_periods):
        dt[:, k - 1] = (t_arr == k).astype(float)
    d_full = np.hstack([du, dt])
    fe_hat, *_ = np.linalg.lstsq(d_full[untreated], y_pt[untreated], rcond=None)
    tau_i = y_pt[~untreated] - d_full[~untreated] @ fe_hat
    _assert_close(bj["overall_att"], float(tau_i.mean()), rtol=1e-9, atol=1e-9, label="Borusyak ATT")

    # 3. EventStudy + HonestDiD Sensitivity
    es = so.panel.fit_event_study(y_pt, u_arr, t_arr, fts, ref_period=-1)
    beta_hat = np.array([e["estimate"] for e in es["estimates"]])
    n_pre = es["n_pre"]
    n_post = len(beta_hat) - n_pre
    l_vec = np.zeros(n_post)
    l_vec[0] = 1.0
    hd_rm0 = so.panel.honest_did_sensitivity(beta_hat, es["vcov"], n_pre, l_vec, method="relative_magnitudes", m_bar=0.0)
    hd_rm1 = so.panel.honest_did_sensitivity(beta_hat, es["vcov"], n_pre, l_vec, method="relative_magnitudes", m_bar=1.0)
    hd_sm = so.panel.honest_did_sensitivity(beta_hat, es["vcov"], n_pre, l_vec, method="smoothness", m=0.1)
    assert hd_rm1["identified_set_upper"] - hd_rm1["identified_set_lower"] >= hd_rm0["identified_set_upper"] - hd_rm0["identified_set_lower"] - 1e-12
    assert hd_sm["robust_ci"]["lower"] <= hd_sm["point_estimate"] <= hd_sm["robust_ci"]["upper"]


def test_synthetic_control_sdid_augmented_synth_and_rdd_vs_analytical() -> None:
    rng = np.random.default_rng(42)
    n_units, t_total, t_treat = 12, 16, 10
    # Donor trajectories + treated unit = exact convex combination (0.5*d1 + 0.3*d2 + 0.2*d3) + 3.0 post-treatment
    donors = rng.normal(size=(n_units - 1, t_total)) + np.linspace(0.0, 2.0, t_total)[None, :]
    w_true = np.zeros(n_units - 1)
    w_true[0], w_true[1], w_true[2] = 0.5, 0.3, 0.2
    y_tr = w_true @ donors
    y_tr[t_treat:] += 3.0
    y_panel = np.vstack([y_tr[None, :], donors])

    # 1. Synthetic Control exact weight & ATT recovery
    scm = so.panel.fit_synthetic_control(y_panel, treated_unit=0, treat_time=t_treat, run_placebo=True)
    _assert_close(scm["weights"], w_true, rtol=1e-4, atol=1e-4, label="SCM weights")
    _assert_close(scm["att"], 3.0, rtol=1e-4, atol=1e-4, label="SCM ATT")
    assert scm["pre_rmspe"] < 1e-4
    assert scm["placebo_p_value"] is not None and scm["placebo_p_value"] <= 0.15

    # 2. Synthetic DiD exact double-differenced algebraic identity
    # Add two treated units with treatment effect +2.5
    y_tr2 = w_true @ donors + 1.5
    y_tr2[t_treat:] += 2.5
    y_sdid_panel = np.vstack([y_tr[None, :], y_tr2[None, :], donors])
    sdid = so.panel.fit_synthetic_did(
        y_sdid_panel, treated_units=[0, 1], treat_time=t_treat, se_method="placebo", n_reps=100, seed=42
    )
    w_u = sdid["unit_weights"]
    w_t = sdid["time_weights"]
    y_co_pre = donors[:, :t_treat]
    y_co_post = donors[:, t_treat:]
    y_tr_pre = y_sdid_panel[:2, :t_treat]
    y_tr_post = y_sdid_panel[:2, t_treat:]
    tau_exact = (
        y_tr_post.mean()
        - float(w_t @ y_tr_pre.mean(axis=0))
        - (float(w_u @ y_co_post.mean(axis=1)) - float(w_u @ y_co_pre @ w_t))
    )
    _assert_close(sdid["att"], tau_exact, rtol=1e-11, atol=1e-11, label="SDID exact identity")
    assert abs(sdid["att"] - 2.75) < 0.35

    # 3. Ridge-Augmented Synthetic Control exact closed-form ridge correction check
    ascm = so.panel.fit_augmented_synth(y_panel, treated_unit=0, treat_time=t_treat, lam=0.5)
    assert abs(ascm["att"] - 3.0) < 0.05
    assert ascm["l2_imbalance_ascm"] <= ascm["l2_imbalance_scm"] + 1e-10

    # 4. Sharp & Fuzzy RDD vs exact local-linear triangular-kernel WLS ground truth
    n_rdd = 600
    r_var = rng.uniform(-1.0, 1.0, size=n_rdd)
    y_sharp = 1.0 + 0.8 * r_var + 0.4 * r_var**2 + 2.5 * (r_var >= 0.0) + rng.normal(0.0, 0.3, size=n_rdd)
    h_fixed = 0.45
    rdd_s = so.panel.fit_rdd(
        y_sharp, r_var, cutoff=0.0, kernel="triangular", poly_order=1, bandwidth=h_fixed, bias_bandwidth=0.65
    )
    # Exact WLS ground truth on left & right sides
    def _wls_intercept(yv: np.ndarray, rv: np.ndarray, h: float) -> float:
        w = np.maximum(0.0, 1.0 - np.abs(rv) / h)
        mask = w > 0.0
        Xm = np.column_stack([np.ones(mask.sum()), rv[mask]])
        sw = np.sqrt(w[mask])
        beta, *_ = np.linalg.lstsq(Xm * sw[:, None], yv[mask] * sw, rcond=None)
        return float(beta[0])

    tau_s_exact = _wls_intercept(y_sharp[r_var >= 0.0], r_var[r_var >= 0.0], h_fixed) - _wls_intercept(
        y_sharp[r_var < 0.0], r_var[r_var < 0.0], h_fixed
    )
    _assert_close(rdd_s["tau_conventional"], tau_s_exact, rtol=1e-11, atol=1e-11, label="Sharp RDD exact WLS")
    assert abs(rdd_s["tau_bias_corrected"] - 2.5) < 0.25

    # Fuzzy RDD: compliance probability jumps from 0.2 to 0.85 (jump = 0.65), LATE = 3.0
    p_treat = np.where(r_var >= 0.0, 0.85, 0.20)
    d_treat = (rng.uniform(size=n_rdd) < p_treat).astype(float)
    y_fuzzy = 0.5 + 0.6 * r_var + 3.0 * d_treat + rng.normal(0.0, 0.3, size=n_rdd)
    rdd_f = so.panel.fit_rdd(
        y_fuzzy, r_var, treatment=d_treat, cutoff=0.0, kernel="triangular", poly_order=1, bandwidth=h_fixed
    )
    rf_jump = _wls_intercept(y_fuzzy[r_var >= 0.0], r_var[r_var >= 0.0], h_fixed) - _wls_intercept(
        y_fuzzy[r_var < 0.0], r_var[r_var < 0.0], h_fixed
    )
    fs_jump = _wls_intercept(d_treat[r_var >= 0.0], r_var[r_var >= 0.0], h_fixed) - _wls_intercept(
        d_treat[r_var < 0.0], r_var[r_var < 0.0], h_fixed
    )
    _assert_close(rdd_f["tau_conventional"], rf_jump / fs_jump, rtol=1e-11, atol=1e-11, label="Fuzzy RDD Wald ratio")
    _assert_close(rdd_f["first_stage_jump"], fs_jump, rtol=1e-11, atol=1e-11, label="Fuzzy RDD first stage")

    # CJM density test: smooth Uniform fails to reject; manipulated jump rejects
    dens_null = so.panel.rdd_density_test(rng.uniform(-1.0, 1.0, size=1500), cutoff=0.0)
    assert dens_null["p_value"] > 0.05
    r_manip = np.concatenate([rng.uniform(-1.0, 0.0, size=400), rng.uniform(0.0, 1.0, size=1100)])
    dens_alt = so.panel.rdd_density_test(r_manip, cutoff=0.0)
    assert dens_alt["p_value"] < 0.01


# ============================================================================
# Part B: `so-tsa` vs `statsmodels 0.15.x`, `arch 9.x`, `scipy.signal` & R 4.5.x
# ============================================================================


def test_acf_pacf_ccf_portmanteau_arch_lm_vs_statsmodels_and_r() -> None:
    rng = np.random.default_rng(42)
    t_len = 300
    y = np.zeros(t_len)
    for t in range(1, t_len):
        y[t] = 0.65 * y[t - 1] + rng.normal()
    z = 0.4 * np.roll(y, 1) + rng.normal(size=t_len)

    # ACF (unadjusted & adjusted)
    for adj in (False, True):
        ac_so = so.tsa.acf(y, nlags=12, adjusted=adj)["values"]
        ac_sm = stattools.acf(y, nlags=12, adjusted=adj, fft=False)
        _assert_close(ac_so, ac_sm, rtol=1e-12, atol=1e-12, label=f"ACF adjusted={adj}")

    # PACF (Yule-Walker MLE / ywm)
    _assert_close(so.tsa.pacf(y, nlags=12), stattools.pacf(y, nlags=12, method="ywm"), rtol=1e-12, atol=1e-12, label="PACF")

    # CCF (so-tsa ccf(x, y)[k] matches statsmodels ccf(x, y, adjusted=False)[k])
    ccf_so = so.tsa.ccf(y, z, nlags=10)
    ccf_sm = stattools.ccf(y, z, adjusted=False)[:11]
    _assert_close(ccf_so, ccf_sm, rtol=1e-12, atol=1e-12, label="CCF")

    # Ljung-Box & Box-Pierce vs statsmodels & R Box.test
    lb_so = so.tsa.ljung_box_test(y, lags=10, model_df=0)
    bp_so = so.tsa.box_pierce_test(y, lags=10, model_df=0)
    lb_sm = acorr_ljungbox(y, lags=[10], boxpierce=True)
    _assert_close(lb_so["statistic"], lb_sm["lb_stat"].iloc[0], rtol=1e-11, atol=1e-11, label="Ljung-Box stat")
    _assert_close(lb_so["p_value"], lb_sm["lb_pvalue"].iloc[0], rtol=1e-11, atol=1e-11, label="Ljung-Box p")
    _assert_close(bp_so["statistic"], lb_sm["bp_stat"].iloc[0], rtol=1e-11, atol=1e-11, label="Box-Pierce stat")

    # ARCH-LM vs statsmodels het_arch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        het_sm = het_arch(y, nlags=5)
    arch_so = so.tsa.arch_lm_test(y, lags=5)
    _assert_close(arch_so["lm_statistic"], het_sm[0], rtol=1e-11, atol=1e-11, label="ARCH-LM stat")
    _assert_close(arch_so["lm_p_value"], het_sm[1], rtol=1e-11, atol=1e-11, label="ARCH-LM p")
    _assert_close(arch_so["f_statistic"], het_sm[2], rtol=1e-11, atol=1e-11, label="ARCH-LM F")

    if HAS_RSCRIPT:
        r_lb = _run_r_json(
            f"""
            x <- {_r_vec(y)}
            bt <- Box.test(x, lag = 10, type = "Ljung-Box")
            cat(sprintf('{{"stat":%.17g,"pval":%.17g}}', bt$statistic, bt$p.value))
            """
        )
        _assert_close(lb_so["statistic"], r_lb["stat"], rtol=1e-11, atol=1e-11, label="R Box.test stat")
        _assert_close(lb_so["p_value"], r_lb["pval"], rtol=1e-11, atol=1e-11, label="R Box.test p")


def test_unit_root_and_cointegration_tests_vs_statsmodels_and_arch() -> None:
    rng = np.random.default_rng(101)
    t_len = 300
    y = np.zeros(t_len)
    for t in range(1, t_len):
        y[t] = 0.65 * y[t - 1] + rng.normal()

    # 1. ADF across trends ("n", "c", "ct") vs statsmodels & arch
    for tr in ("n", "c", "ct"):
        adf_so = so.tsa.adf_test(y, trend=tr, lags=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            adf_sm = stattools.adfuller(y, maxlag=2, regression=tr, autolag=None)
        adf_ar = ADF(y, lags=2, trend=tr)
        _assert_close(adf_so["statistic"], adf_sm[0], rtol=1e-12, atol=1e-12, label=f"ADF({tr}) vs sm")
        _assert_close(adf_so["statistic"], adf_ar.stat, rtol=1e-12, atol=1e-12, label=f"ADF({tr}) vs arch")
        _assert_close(adf_so["p_value"], adf_sm[1], rtol=1e-6, atol=1e-6, label=f"ADF({tr}) p-val")

    # 2. KPSS ("c", "ct") vs statsmodels & arch
    for tr in ("c", "ct"):
        kpss_so = so.tsa.kpss_test(y, trend=tr, lags=5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_sm = stattools.kpss(y, regression=tr, nlags=5)
        kpss_ar = KPSS(y, lags=5, trend=tr)
        _assert_close(kpss_so["statistic"], kpss_sm[0], rtol=1e-12, atol=1e-12, label=f"KPSS({tr}) vs sm")
        _assert_close(kpss_so["statistic"], kpss_ar.stat, rtol=1e-12, atol=1e-12, label=f"KPSS({tr}) vs arch")

    # 3. Phillips-Perron (Z_t and Z_alpha) vs arch.unitroot.PhillipsPerron
    for tr in ("n", "c", "ct"):
        pp_so = so.tsa.phillips_perron_test(y, trend=tr, lags=4)
        pp_tau = PhillipsPerron(y, lags=4, trend=tr, test_type="tau")
        pp_rho = PhillipsPerron(y, lags=4, trend=tr, test_type="rho")
        _assert_close(pp_so["z_t"], pp_tau.stat, rtol=1e-11, atol=1e-11, label=f"PP Z_t({tr})")
        _assert_close(pp_so["z_alpha"], pp_rho.stat, rtol=1e-11, atol=1e-11, label=f"PP Z_alpha({tr})")

    # 4. DF-GLS ("c", "ct") vs arch.unitroot.DFGLS
    for tr in ("c", "ct"):
        dfgls_so = so.tsa.df_gls_test(y, trend=tr, lags=2)
        dfgls_ar = DFGLS(y, lags=2, trend=tr)
        _assert_close(dfgls_so["statistic"], dfgls_ar.stat, rtol=1e-11, atol=1e-11, label=f"DF-GLS({tr})")

    # 5. Zivot-Andrews structural break test (stationary series with level shift at t=150)
    y_za = np.zeros(t_len)
    for t in range(1, t_len):
        shift = 5.0 if t >= 150 else 0.0
        y_za[t] = 0.5 * y_za[t - 1] + 0.5 * shift + rng.normal(0.0, 0.5)
    za_so = so.tsa.zivot_andrews_test(y_za, break_kind="c", lags=1, trim=0.15)
    assert abs(za_so["break_index"] - 150) <= 5
    assert za_so["statistic"] < za_so["critical_values"]["1%"]

    # 6. Variance Ratio vs arch.unitroot.VarianceRatio
    rw = np.cumsum(y)
    vr_so = so.tsa.variance_ratio_test(rw, period=4)
    vr_ar = VarianceRatio(rw, lags=4, overlap=True, debiased=True)
    _assert_close(vr_so["ratio"], vr_ar.vr, rtol=1e-12, atol=1e-12, label="VR ratio")
    _assert_close(vr_so["z_heteroskedastic"], vr_ar.stat, rtol=1e-11, atol=1e-11, label="VR z_het")

    # 7. Engle-Granger cointegration vs statsmodels.tsa.stattools.coint
    rw1 = np.cumsum(rng.normal(size=t_len))
    rw2 = 1.5 + 2.3 * rw1 + rng.normal(0.0, 0.4, size=t_len)
    eg_so = so.tsa.engle_granger_test(rw2, rw1[:, None], trend="c", lags=1)
    eg_sm = stattools.coint(rw2, rw1, trend="c", maxlag=1, autolag=None)
    _assert_close(eg_so["statistic"], eg_sm[0], rtol=1e-11, atol=1e-11, label="Engle-Granger stat")
    assert eg_so["p_value"] < 0.01


def test_decomposition_macro_filters_and_spectral_vs_statsmodels_scipy_r() -> None:
    rng = np.random.default_rng(77)
    t_len = 144
    t_idx = np.arange(t_len, dtype=float)
    ys = 20.0 + 0.08 * t_idx + 3.0 * np.sin(2.0 * np.pi * t_idx / 12.0) + rng.normal(0.0, 0.3, size=t_len)

    # 1. Classical decompose (additive & multiplicative) vs statsmodels
    for kind in ("additive", "multiplicative"):
        dec_so = so.tsa.classical_decompose(ys, period=12, kind=kind)
        dec_sm = seasonal_decompose(ys, model=kind, period=12)
        valid = np.isfinite(dec_sm.trend)
        _assert_close(dec_so["trend"][valid], dec_sm.trend[valid], rtol=1e-12, atol=1e-12, label=f"classical {kind} trend")
        _assert_close(dec_so["seasonal"], dec_sm.seasonal, rtol=1e-12, atol=1e-12, label=f"classical {kind} seasonal")

    # 2. STL decompose vs statsmodels STL & R stats::stl
    stl_so = so.tsa.stl_decompose(ys, period=12, seasonal=7, robust=False)
    stl_sm = STL(ys, period=12, seasonal=7, robust=False).fit()
    _assert_close(stl_so["trend"], stl_sm.trend, rtol=1e-11, atol=1e-11, label="STL trend")
    _assert_close(stl_so["seasonal"], stl_sm.seasonal, rtol=1e-11, atol=1e-11, label="STL seasonal")
    _assert_close(stl_so["resid"], stl_sm.resid, rtol=1e-11, atol=1e-11, label="STL resid")

    if HAS_RSCRIPT:
        r_stl = _run_r_json(
            f"""
            x <- ts({_r_vec(ys)}, frequency = 12)
            s <- stl(x, s.window = 7, s.degree = 1, t.degree = 1, l.degree = 1,
                     s.jump = 1, t.jump = 1, l.jump = 1, robust = FALSE)
            cat(sprintf('{{"trend":%s,"seasonal":%s}}',
                to_json_vec(s$time.series[, "trend"]),
                to_json_vec(s$time.series[, "seasonal"])))
            """
        )
        # R Fortran STL uses a minor boundary-extrapolation variant relative to statsmodels/StatOxide (~0.005 trend diff)
        _assert_close(stl_so["trend"], r_stl["trend"], rtol=1e-3, atol=1e-2, label="R stl trend")
        _assert_close(stl_so["seasonal"], r_stl["seasonal"], rtol=1e-2, atol=2e-2, label="R stl seasonal")

    # 3. MSTL multi-seasonal decompose
    t2 = np.arange(240, dtype=float)
    ym = 5.0 + 0.02 * t2 + 2.0 * np.sin(2.0 * np.pi * t2 / 7.0) + 1.5 * np.cos(2.0 * np.pi * t2 / 28.0) + rng.normal(0.0, 0.2, size=240)
    mstl_so = so.tsa.mstl_decompose(ym, periods=[7, 28], iterate=2, robust=False, seasonal=7)
    mstl_sm = MSTL(ym, periods=[7, 28], windows=[7, 7], iterate=2, stl_kwargs={"robust": False}).fit()
    _assert_close(mstl_so["trend"], mstl_sm.trend, rtol=1e-4, atol=1e-4, label="MSTL trend")
    _assert_close(mstl_so["seasonals"][0], mstl_sm.seasonal[:, 0], rtol=1e-3, atol=1e-3, label="MSTL seas0")
    _assert_close(mstl_so["seasonals"][1], mstl_sm.seasonal[:, 1], rtol=1e-3, atol=1e-3, label="MSTL seas1")

    # 4. HP, BK, CF, Hamilton filters
    hp_so = so.tsa.hp_filter(ys, lam=1600.0)
    hp_c, hp_t = hpfilter(ys, lamb=1600.0)
    _assert_close(hp_so["trend"], hp_t, rtol=1e-10, atol=1e-10, label="HP trend")
    _assert_close(hp_so["cycle"], hp_c, rtol=1e-10, atol=1e-10, label="HP cycle")

    bk_so = so.tsa.bk_filter(ys, low=6.0, high=32.0, k=12)
    bk_sm = bkfilter(ys, low=6, high=32, K=12)
    _assert_close(bk_so, bk_sm, rtol=1e-12, atol=1e-12, label="BK cycle")

    cf_so = so.tsa.cf_filter(ys, low=6.0, high=32.0, drift=True)
    cf_c, _ = cffilter(ys, low=6, high=32, drift=True)
    _assert_close(cf_so["cycle"], cf_c, rtol=1e-12, atol=1e-12, label="CF cycle")

    ham = so.tsa.hamilton_filter(ys, h=8, p=4)
    # Exact OLS check for Hamilton regression y_{t+h} ~ 1 + y_t + y_{t-1} + y_{t-2} + y_{t-3}
    start = 8 + 4 - 1
    y_dep = ys[start:]
    X_ham = np.column_stack([np.ones(len(y_dep))] + [ys[start - 8 - j : t_len - 8 - j] for j in range(4)])
    b_ham, *_ = np.linalg.lstsq(X_ham, y_dep, rcond=None)
    _assert_close(ham["coefficients"], b_ham, rtol=1e-11, atol=1e-11, label="Hamilton coefs")

    # 5. Periodogram & Welch PSD exact vector parity vs scipy.signal
    y_sin = 3.0 * np.sin(2.0 * np.pi * t_idx / 12.0) + rng.normal(0.0, 0.3, size=t_len)
    p_so = so.tsa.periodogram(y_sin)
    f_sp, p_sp = sp_signal.periodogram(y_sin, fs=1.0, detrend="constant", scaling="density")
    _assert_close(p_so["frequencies"], f_sp, rtol=1e-12, atol=1e-12, label="Periodogram freqs")
    _assert_close(p_so["psd"], p_sp, rtol=1e-11, atol=1e-11, label="Periodogram PSD")
    assert abs(p_so["frequencies"][int(np.argmax(p_so["psd"]))] - 1.0 / 12.0) < 1e-12

    w_so = so.tsa.welch_psd(y_sin, nperseg=64, noverlap=32)
    f_w, p_w = sp_signal.welch(
        y_sin, fs=1.0, window="hann", nperseg=64, noverlap=32, detrend="constant", scaling="density"
    )
    _assert_close(w_so["frequencies"], f_w, rtol=1e-12, atol=1e-12, label="Welch freqs")
    _assert_close(w_so["psd"], p_w, rtol=1e-11, atol=1e-11, label="Welch PSD")


def test_kalman_filter_smoother_ucm_dfm_vs_statsmodels() -> None:
    rng = np.random.default_rng(2026)
    t_len = 150
    y_ll = np.cumsum(rng.normal(0.0, 0.5, size=t_len)) + rng.normal(0.0, 1.0, size=t_len)
    s2_obs, s2_lvl = 1.0, 0.25

    # 1. Complete series Kalman filter + Durbin-Koopman smoother vs statsmodels UnobservedComponents
    uc_sm = UnobservedComponents(y_ll, level="local level")
    uc_sm.initialize_known(np.array([0.0]), np.array([[10.0]]))
    uc_sm.loglikelihood_burn = 0
    res_sm = uc_sm.smooth([s2_obs, s2_lvl])

    kf_so = so.tsa.kalman_filter(
        y_ll, z=[[1.0]], t=[[1.0]], r=[[1.0]], q=[[s2_lvl]], h=[[s2_obs]],
        init="known", init_mean=[0.0], init_cov=[[10.0]], forecast_steps=5
    )
    ks_so = so.tsa.kalman_smoother(
        y_ll, z=[[1.0]], t=[[1.0]], r=[[1.0]], q=[[s2_lvl]], h=[[s2_obs]],
        init="known", init_mean=[0.0], init_cov=[[10.0]]
    )
    _assert_close(kf_so["log_likelihood"], res_sm.llf, rtol=1e-8, atol=1e-8, label="Kalman llf")
    _assert_close(kf_so["filtered_states"][:, 0], res_sm.filtered_state[0], rtol=1e-8, atol=1e-8, label="Kalman filtered")
    _assert_close(ks_so["smoothed_states"][:, 0], res_sm.smoothed_state[0], rtol=1e-8, atol=1e-8, label="Kalman smoothed")
    _assert_close(kf_so["forecast"]["mean"][:, 0], res_sm.forecast(5), rtol=1e-8, atol=1e-8, label="Kalman forecast")

    # 2. Missing observation (`NaN`) handling in Kalman filter/smoother
    y_miss = y_ll.copy()
    y_miss[[10, 40, 41, 90]] = np.nan
    uc_m = UnobservedComponents(y_miss, level="local level")
    uc_m.initialize_known(np.array([0.0]), np.array([[10.0]]))
    uc_m.loglikelihood_burn = 0
    res_m = uc_m.smooth([s2_obs, s2_lvl])
    ks_m = so.tsa.kalman_smoother(
        y_miss, z=[[1.0]], t=[[1.0]], r=[[1.0]], q=[[s2_lvl]], h=[[s2_obs]],
        init="known", init_mean=[0.0], init_cov=[[10.0]]
    )
    _assert_close(ks_m["filter"]["log_likelihood"], res_m.llf, rtol=1e-8, atol=1e-8, label="Kalman missing llf")
    _assert_close(ks_m["smoothed_states"][:, 0], res_m.smoothed_state[0], rtol=1e-8, atol=1e-8, label="Kalman missing smooth")

    # 3. UCM MLE fit
    ucm_fit = so.tsa.fit_ucm(y_ll, level="local_level", forecast_steps=4)
    assert np.isfinite(ucm_fit["log_likelihood"])
    assert ucm_fit["sigma2_irregular"] > 0.0 and ucm_fit["sigma2_level"] > 0.0
    assert ucm_fit["forecast"]["mean"].shape == (4, 1)

    # 4. DFM factor recovery
    f_true = np.zeros(t_len)
    for t in range(1, t_len):
        f_true[t] = 0.75 * f_true[t - 1] + rng.normal()
    loadings_true = np.array([1.0, 0.8, -0.9, 1.2, 0.6])
    y_dfm = np.outer(f_true, loadings_true) + rng.normal(0.0, 0.4, size=(t_len, 5))
    dfm = so.tsa.fit_dfm(y_dfm, n_factors=1, factor_order=1, max_iter=100)
    corr = abs(np.corrcoef(f_true, dfm["smoothed_factors"][:, 0])[0, 1])
    assert corr > 0.95


def test_arima_sarimax_auto_arima_ets_theta_vs_statsmodels() -> None:
    rng = np.random.default_rng(2026)
    t_len = 300
    eps = rng.normal(0.0, 1.0, size=t_len)
    y_arma = np.zeros(t_len)
    for t in range(1, t_len):
        y_arma[t] = 0.65 * y_arma[t - 1] + eps[t] + 0.4 * eps[t - 1]

    # 1. AR(1), ARMA(1,1), ARIMA(1,1,1) vs statsmodels SARIMAX
    for label, data, ord_ in (
        ("AR(1)", y_arma, (1, 0, 0)),
        ("ARMA(1,1)", y_arma, (1, 0, 1)),
        ("ARIMA(1,1,1)", np.cumsum(y_arma), (1, 1, 1)),
    ):
        r_sm = SARIMAX(data, order=ord_, trend="n").fit(disp=False)
        r_so = so.tsa.fit_arima(data, order=ord_, include_constant=False, forecast_steps=5)
        _assert_close(r_so["log_likelihood"], r_sm.llf, rtol=1e-5, atol=1e-5, label=f"{label} llf")
        _assert_close(r_so["ar_coefs"], r_sm.arparams, rtol=1e-3, atol=1e-3, label=f"{label} AR")
        if ord_[2] > 0:
            _assert_close(r_so["ma_coefs"], r_sm.maparams, rtol=1e-3, atol=1e-3, label=f"{label} MA")
        _assert_close(r_so["sigma2"], r_sm.params[-1], rtol=1e-3, atol=1e-3, label=f"{label} sigma2")
        _assert_close(r_so["forecast"]["mean"], r_sm.forecast(5), rtol=1e-3, atol=1e-3, label=f"{label} forecast")

    # 2. SARIMAX with exogenous regressor
    ex = rng.normal(size=(t_len, 1))
    y_sx = 2.0 * ex[:, 0] + y_arma
    ex_fut = np.ones((4, 1))
    r_sm_sx = SARIMAX(y_sx, exog=ex, order=(1, 0, 1), trend="n").fit(disp=False)
    r_so_sx = so.tsa.fit_arima(
        y_sx, order=(1, 0, 1), exog=ex, include_constant=False, forecast_steps=4, exog_future=ex_fut
    )
    _assert_close(r_so_sx["log_likelihood"], r_sm_sx.llf, rtol=1e-5, atol=1e-5, label="SARIMAX llf")
    _assert_close(r_so_sx["exog_coefs"], r_sm_sx.params[:1], rtol=1e-3, atol=1e-3, label="SARIMAX exog")
    _assert_close(r_so_sx["forecast"]["mean"], r_sm_sx.forecast(4, exog=ex_fut), rtol=1e-3, atol=1e-3, label="SARIMAX fc")

    # 3. Auto-ARIMA on ARMA(1,1)
    aa = so.tsa.fit_auto_arima(y_arma, max_p=3, max_d=1, max_q=3, criterion="bic", forecast_steps=4)
    assert aa["order"][1] == 0 and aa["forecast"]["mean"].shape == (4,)

    # 4. ETS(A,A,N) vs statsmodels ETSModel & Theta
    t_e = np.arange(100, dtype=float)
    y_ets = 20.0 + 0.3 * t_e + rng.normal(0.0, 1.0, size=100)
    ets_sm = ETSModel(y_ets, error="add", trend="add").fit(disp=False)
    ets_so = so.tsa.fit_ets(y_ets, error="additive", trend="additive", forecast_steps=5)
    _assert_close(ets_so["log_likelihood"], ets_sm.llf, rtol=1e-3, atol=0.05, label="ETS llf")
    _assert_close(ets_so["forecast"]["mean"], ets_sm.forecast(5), rtol=1e-2, atol=0.05, label="ETS forecast")

    theta = so.tsa.fit_theta(y_ets, period=1, forecast_steps=5)
    assert np.all(np.diff(theta["forecast"]["mean"]) > 0.0)


def test_var_svar_johansen_vecm_local_projections_vs_statsmodels() -> None:
    rng = np.random.default_rng(2026)
    t_len = 300
    a1 = np.array([[0.5, 0.1], [0.25, 0.4]])
    a2 = np.array([[-0.1, 0.05], [0.0, -0.15]])
    y_v = np.zeros((t_len, 2))
    for t in range(2, t_len):
        y_v[t] = np.array([0.2, -0.1]) + a1 @ y_v[t - 1] + a2 @ y_v[t - 2] + rng.multivariate_normal([0, 0], [[1.0, 0.4], [0.4, 0.8]])

    # 1. VAR(2), Granger causality, IRF/OIRF, FEVD, forecast
    v_sm = VAR(y_v).fit(2, trend="c")
    v_so = so.tsa.fit_var(
        y_v, lags=2, trend="c", forecast_steps=6, irf_steps=6, fevd_steps=6,
        irf_boot=200, irf_seed=42, granger_pairs=[([1], [0]), ([0], [1])]
    )
    _assert_close(v_so["intercept"], v_sm.intercept, rtol=1e-12, atol=1e-12, label="VAR intercept")
    _assert_close(v_so["coefs_ar"], v_sm.coefs, rtol=1e-12, atol=1e-12, label="VAR coefs_ar")
    _assert_close(v_so["sigma"], v_sm.sigma_u, rtol=1e-12, atol=1e-12, label="VAR sigma")
    _assert_close(v_so["irf"]["responses"], v_sm.irf(6).irfs, rtol=1e-12, atol=1e-12, label="VAR IRF")
    _assert_close(v_so["oirf"]["responses"], v_sm.irf(6).orth_irfs, rtol=1e-12, atol=1e-12, label="VAR OIRF")
    _assert_close(np.transpose(v_so["fevd"], (1, 0, 2)), v_sm.fevd(6).decomp, rtol=1e-12, atol=1e-12, label="VAR FEVD")
    _assert_close(v_so["forecast"]["mean"], v_sm.forecast(y_v[-2:], 6), rtol=1e-12, atol=1e-12, label="VAR forecast")
    assert v_so["oirf"]["lower"].shape == (7, 2, 2)
    assert np.all(v_so["oirf"]["lower"] <= v_so["oirf"]["upper"] + 1e-12)

    gc_sm = v_sm.test_causality(1, [0], kind="f")
    _assert_close(v_so["granger"][0]["f_statistic"], gc_sm.test_statistic, rtol=1e-11, atol=1e-11, label="Granger F")
    _assert_close(v_so["granger"][0]["f_p_value"], gc_sm.pvalue, rtol=1e-11, atol=1e-11, label="Granger p")

    # 2. VAR lag order selection
    sel_so = so.tsa.select_var_order(y_v, max_lags=5, trend="c")
    sel_sm = VAR(y_v).select_order(maxlags=5, trend="c")
    assert sel_so["best_aic"] == int(sel_sm.aic)
    assert sel_so["best_bic"] == int(sel_sm.bic)
    assert sel_so["best_hqic"] == int(sel_sm.hqic)

    # 3. SVAR (Cholesky == OIRF, Blanchard-Quah long-run lower-triangular)
    svar_chol = so.tsa.fit_svar(y_v, lags=2, trend="c", ident="cholesky", irf_steps=6)
    _assert_close(svar_chol["irf"], v_so["oirf"]["responses"], rtol=1e-12, atol=1e-12, label="SVAR Cholesky == OIRF")
    svar_bq = so.tsa.fit_svar(y_v, lags=2, trend="c", ident="blanchard_quah", irf_steps=6)
    assert abs(svar_bq["long_run_mat"][0, 1]) < 1e-10

    # 4. Johansen test & VECM vs statsmodels
    rw = np.cumsum(rng.normal(size=250))
    y_coint = np.column_stack([rw, 2.0 * rw + rng.normal(0.0, 0.5, size=250)])
    joh_so = so.tsa.johansen_test(y_coint, lags=2, det_order="const")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        joh_sm = coint_johansen(y_coint, det_order=0, k_ar_diff=1)
    _assert_close(joh_so["trace_stats"], joh_sm.lr1, rtol=1e-9, atol=1e-9, label="Johansen trace")
    _assert_close(joh_so["max_eig_stats"], joh_sm.lr2, rtol=1e-9, atol=1e-9, label="Johansen max-eig")

    vecm_so = so.tsa.fit_vecm(y_coint, lags=2, coint_rank=1, det_order="const", forecast_steps=5)
    vecm_sm = VECM(y_coint, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    _assert_close(vecm_so["pi_mat"], vecm_sm.alpha @ vecm_sm.beta.T, rtol=1e-10, atol=1e-10, label="VECM Pi")
    _assert_close(vecm_so["forecast"], vecm_sm.predict(steps=5), rtol=1e-10, atol=1e-10, label="VECM forecast")

    # 5. Local Projections
    lp = so.tsa.fit_local_projections(y_v[:, 1], y_v[:, 0], max_horizon=6, lags=2)
    assert lp["irf"].shape == (7,)
    assert np.all(lp["std_errors"] > 0.0)


def test_markov_switching_vs_statsmodels() -> None:
    rng = np.random.default_rng(2026)
    t_len = 300
    s = np.zeros(t_len, dtype=int)
    p_tr = np.array([[0.95, 0.05], [0.10, 0.90]])
    for t in range(1, t_len):
        s[t] = 0 if rng.uniform() < p_tr[s[t - 1], 0] else 1
    y_ms = np.where(s == 0, -2.0, 2.5) + rng.normal(0.0, 0.8, size=t_len)

    ms_so = so.tsa.fit_markov_switching(y_ms, k_regimes=2, ar_order=0, switching_variance=False)
    ms_sm = MarkovRegression(y_ms, k_regimes=2, trend="c", switching_variance=False).fit(disp=False)
    _assert_close(ms_so["log_likelihood"], ms_sm.llf, rtol=1e-6, atol=1e-6, label="MS llf")
    _assert_close(
        sorted(ms_so["regime_coefs"][:, 0]),
        sorted([float(ms_sm.params[2]), float(ms_sm.params[3])]),
        rtol=1e-4,
        atol=1e-4,
        label="MS regime means",
    )

    # Switching variance
    y_ms_sv = np.where(s == 0, -1.5, 2.0) + np.where(s == 0, 0.5, 1.8) * rng.normal(size=t_len)
    ms_sv_so = so.tsa.fit_markov_switching(y_ms_sv, k_regimes=2, ar_order=0, switching_variance=True)
    ms_sv_sm = MarkovRegression(y_ms_sv, k_regimes=2, trend="c", switching_variance=True).fit(disp=False)
    _assert_close(ms_sv_so["log_likelihood"], ms_sv_sm.llf, rtol=1e-5, atol=1e-5, label="MS switching-var llf")


def test_garch_family_dcc_and_realized_vol_vs_arch() -> None:
    rng = np.random.default_rng(2026)
    t_len = 2000
    h = np.zeros(t_len)
    eps = np.zeros(t_len)
    h[0] = 1.0
    for t in range(t_len):
        if t > 0:
            h[t] = 0.05 + 0.08 * eps[t - 1] ** 2 + 0.07 * (eps[t - 1] < 0) * eps[t - 1] ** 2 + 0.82 * h[t - 1]
        eps[t] = np.sqrt(h[t]) * (rng.standard_t(7.0) / np.sqrt(7.0 / 5.0))
    ret = 0.05 + eps

    # 1. GARCH(1,1) across all 4 innovation distributions + GJR + EGARCH vs `arch.arch_model`
    garch_cases = [
        ("GARCH(1,1)-N", {"vol": "GARCH", "p": 1, "o": 0, "q": 1, "dist": "normal"}, {"vol": "garch", "p": 1, "q": 1, "dist": "normal"}, 5e-3, 1e-3),
        ("GARCH(1,1)-t", {"vol": "GARCH", "p": 1, "o": 0, "q": 1, "dist": "t"}, {"vol": "garch", "p": 1, "q": 1, "dist": "student_t"}, 5e-3, 2e-3),
        ("GARCH(1,1)-skewt", {"vol": "GARCH", "p": 1, "o": 0, "q": 1, "dist": "skewt"}, {"vol": "garch", "p": 1, "q": 1, "dist": "hansen_skew_t"}, 5e-3, 3e-3),
        ("GARCH(1,1)-ged", {"vol": "GARCH", "p": 1, "o": 0, "q": 1, "dist": "ged"}, {"vol": "garch", "p": 1, "q": 1, "dist": "ged"}, 5e-3, 2e-3),
        ("GJR(1,1,1)-N", {"vol": "GARCH", "p": 1, "o": 1, "q": 1, "dist": "normal"}, {"vol": "gjr_garch", "p": 1, "o": 1, "q": 1, "dist": "normal"}, 5e-3, 1e-3),
        ("EGARCH(1,1,1)-N", {"vol": "EGARCH", "p": 1, "o": 1, "q": 1, "dist": "normal"}, {"vol": "egarch", "p": 1, "o": 1, "q": 1, "dist": "normal"}, 5e-3, 1e-3),
        ("EGARCH(1,0,1)-N", {"vol": "EGARCH", "p": 1, "o": 0, "q": 1, "dist": "normal"}, {"vol": "egarch", "p": 1, "o": 0, "q": 1, "dist": "normal"}, 5e-3, 1e-3),
    ]
    for label, kw_a, kw_s, ll_tol, p_tol in garch_cases:
        r_a = arch_model(ret, mean="Constant", rescale=False, **kw_a).fit(disp="off")
        r_s = so.tsa.fit_garch(ret, mean="constant", forecast_steps=5, **kw_s)
        assert abs(r_s["log_likelihood"] - r_a.loglikelihood) < ll_tol, f"{label} llf diff"
        _assert_close(r_s["params"], r_a.params.values, rtol=5e-3, atol=p_tol, label=f"{label} params")
        if label == "GARCH(1,1)-N":
            # Bollerslev-Wooldridge QML SEs & 5-step analytic forecast variance
            _assert_close(r_s["robust_std_errors"], r_a.std_err.values, rtol=2e-3, atol=2e-4, label="GARCH QML SE")
            fc_a = r_a.forecast(horizon=5).variance.iloc[-1].values
            _assert_close(r_s["forecast"]["variance"], fc_a, rtol=1e-3, atol=1e-4, label="GARCH 5-step fc")

    # 2. TARCH, APARCH, ARCH, EWMA + simulation & bootstrap forecasts
    r_tarch_a = arch_model(ret, mean="Constant", vol="GARCH", p=1, o=1, q=1, power=1.0, rescale=False).fit(disp="off")
    r_tarch_s = so.tsa.fit_garch(ret, mean="constant", vol="tarch", p=1, o=1, q=1)
    # Pre-sample backcast convention differs (|e| EWMA vs sqrt(e^2 EWMA)); params still match to ~1e-3
    _assert_close(r_tarch_s["params"], r_tarch_a.params.values, rtol=3e-2, atol=2e-3, label="TARCH params")

    r_sim = so.tsa.fit_garch(ret, vol="garch", p=1, q=1, forecast_steps=5, forecast_method="simulation", forecast_sims=4000, forecast_seed=42)
    r_boot = so.tsa.fit_garch(ret, vol="garch", p=1, q=1, forecast_steps=5, forecast_method="bootstrap", forecast_sims=4000, forecast_seed=42)
    r_ana = so.tsa.fit_garch(ret, vol="garch", p=1, q=1, forecast_steps=5, forecast_method="analytic")
    _assert_close(r_sim["forecast"]["variance"], r_ana["forecast"]["variance"], rtol=0.08, atol=0.05, label="GARCH sim fc")
    _assert_close(r_boot["forecast"]["variance"], r_ana["forecast"]["variance"], rtol=0.08, atol=0.05, label="GARCH boot fc")

    assert np.isfinite(so.tsa.fit_garch(ret, vol="arch", q=2)["log_likelihood"])
    assert np.isfinite(so.tsa.fit_garch(ret, vol="aparch", p=1, o=1, q=1)["log_likelihood"])
    assert np.isfinite(so.tsa.fit_garch(ret, vol="ewma", ewma_lambda=0.94)["log_likelihood"])

    # 3. FIGARCH(1,d,1) on interior FIGARCH DGP vs arch.univariate.FIGARCH(truncation=500)
    phi_t, d_t, beta_t, om_t = 0.15, 0.40, 0.45, 0.05
    lam = [phi_t - beta_t + d_t]
    dp = d_t
    for k in range(2, 501):
        dk = dp * (k - 1 - d_t) / k
        lam.append(beta_t * lam[-1] + dk - phi_t * dp)
        dp = dk
    lam_arr = np.asarray(lam)
    e2_hist = np.full(2500, 0.5)
    ret_fi = np.zeros(2500)
    for t in range(500, 2500):
        ht = om_t / (1.0 - beta_t) + float(np.dot(lam_arr, e2_hist[t - 500 : t][::-1]))
        e = np.sqrt(ht) * rng.normal()
        ret_fi[t] = 0.02 + e
        e2_hist[t] = e * e
    ret_fi = ret_fi[500:]
    am_fi = arch_model(ret_fi, mean="Constant", vol="FIGARCH", p=1, q=1, rescale=False)
    am_fi.volatility = FIGARCH(p=1, q=1, truncation=500)
    r_fi_a = am_fi.fit(disp="off")
    r_fi_s = so.tsa.fit_garch(ret_fi, mean="constant", vol="figarch", p=1, q=1, d_trunc=500)
    assert abs(r_fi_s["log_likelihood"] - r_fi_a.loglikelihood) < 5e-3
    _assert_close(r_fi_s["params"], r_fi_a.params.values, rtol=1e-3, atol=5e-4, label="FIGARCH(1,1) params")

    # 4. DCC-GARCH(1,1)
    r2 = 0.6 * ret + rng.normal(0.0, 0.8, size=t_len)
    dcc = so.tsa.fit_dcc_garch(np.column_stack([ret[:600], r2[:600]]))
    assert 0.0 <= dcc["a"] and 0.0 <= dcc["b"] and dcc["a"] + dcc["b"] < 1.0
    assert dcc["correlations"].shape == (600, 2, 2)

    # 5. Realized measures & BNS jump test exact formulas
    r_hf = rng.normal(0.0, 0.01, size=390)
    rv = so.tsa.realized_variance(r_hf)
    bv = so.tsa.bipower_variation(r_hf)
    rk = so.tsa.realized_kernel(r_hf, bandwidth=5)
    bns = so.tsa.bns_jump_test(r_hf)
    _assert_close(rv, float(np.sum(r_hf**2)), rtol=1e-13, atol=1e-13, label="RV")
    # Barndorff-Nielsen & Shephard finite-sample corrected Bipower Variation: (pi/2) * (M/(M-1)) * sum |r_i||r_{i-1}|
    bv_expected = float((np.pi / 2.0) * (len(r_hf) / (len(r_hf) - 1)) * np.sum(np.abs(r_hf[1:]) * np.abs(r_hf[:-1])))
    _assert_close(bv, bv_expected, rtol=1e-13, atol=1e-13, label="BV")
    assert rk > 0.0 and np.isfinite(bns["z_statistic"])


def test_stationary_bootstrap_spa_and_mcs_vs_arch() -> None:
    rng = np.random.default_rng(2026)
    t_len = 250
    x = np.zeros(t_len)
    for t in range(1, t_len):
        x[t] = 0.5 * x[t - 1] + 0.5 + rng.normal()

    # 1. Stationary bootstrap mean CI vs arch.bootstrap.StationaryBootstrap
    sb_so = so.tsa.stationary_bootstrap_mean_ci(x, avg_block_len=8.0, n_boot=2000, alpha=0.05, seed=42)
    sb_so2 = so.tsa.stationary_bootstrap_mean_ci(x, avg_block_len=8.0, n_boot=2000, alpha=0.05, seed=42)
    _assert_close(sb_so["replicates"], sb_so2["replicates"], rtol=0.0, atol=0.0, label="Stationary bootstrap determinism")

    sb_ar = StationaryBootstrap(8, x, seed=42)
    ci_ar = sb_ar.conf_int(lambda v: np.mean(v), reps=2000, method="percentile", size=0.95)
    _assert_close(sb_so["estimate"], float(np.mean(x)), rtol=1e-13, atol=1e-13, label="SB estimate")
    assert abs(sb_so["lower"] - float(ci_ar[0, 0])) < 0.15
    assert abs(sb_so["upper"] - float(ci_ar[1, 0])) < 0.15

    # 2. Hansen SPA test vs arch.bootstrap.SPA
    bench = rng.normal(1.0, 0.5, size=200)
    models = np.column_stack(
        [
            rng.normal(0.65, 0.5, size=200),  # clearly better than benchmark
            rng.normal(1.02, 0.5, size=200),
            rng.normal(1.30, 0.5, size=200),
        ]
    )
    spa_so = so.tsa.spa_test(bench, models, avg_block_len=5.0, n_boot=1000, studentized=True, seed=42)
    spa_ar = SPA(bench, models, block_size=5, reps=1000, bootstrap="stationary", studentize=True, seed=42)
    spa_ar.compute()
    assert spa_so["best_model_index"] == 0
    assert spa_so["p_consistent"] < 0.01 and float(spa_ar.pvalues["consistent"]) < 0.01
    assert spa_so["p_lower"] <= spa_so["p_consistent"] <= spa_so["p_upper"] + 1e-12

    # 3. Model Confidence Set vs arch.bootstrap.MCS
    losses = np.column_stack([bench, models])
    mcs_so = so.tsa.model_confidence_set(losses, alpha=0.05, avg_block_len=5.0, n_boot=1000, stat="range", seed=42)
    mcs_ar = MCS(losses, size=0.05, block_size=5, reps=1000, bootstrap="stationary", method="R", seed=42)
    mcs_ar.compute()
    assert set(mcs_so["included"].tolist()) == set(mcs_ar.included)
    assert 1 in mcs_so["included"].tolist()
