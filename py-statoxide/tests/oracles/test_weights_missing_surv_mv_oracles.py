"""Live ecosystem oracle tests for Wave A1c: typed ADR-005 Weights & MissingPolicy across
survival, multivar, and infer, plus all 7 promoted frozen Python result handles
(`CoxPhResult`, `AftResult`, `ArimaResult`, `GarchResult`, `VarResult`, `PcaResult`, `SemResult`),
`fit_aft_formula`, `weighted_mean_estimate`, and `etable([ols, cox, aft])`.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
from lifelines import WeibullAFTFitter
from sklearn.decomposition import PCA

import statoxide as so

pytestmark = pytest.mark.oracle


def _has_r_survival() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            "quit(status = if (requireNamespace('survival', quietly=TRUE)) 0 else 1)",
        ],
        capture_output=True,
        check=False,
    )
    return proc.returncode == 0


HAS_R_SURVIVAL = _has_r_survival()


def _run_r_json(code: str) -> dict:
    proc = subprocess.run(
        ["Rscript", "--vanilla", "-e", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=30.0,
    )
    return json.loads(proc.stdout.strip())


def test_cox_ph_efron_sampling_and_frequency_15digit_fixtures_vs_r() -> None:
    """Verify ADR-005 §4.2 15-digit Cox Efron Sampling & Frequency fixtures + live R parity."""
    time = np.array([2.0, 3.0, 3.0, 5.0, 7.0, 9.0])
    event = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    x = np.array([[0.2], [1.1], [-0.5], [0.8], [1.5], [-0.2]])
    pw = np.array([1.5, 0.7, 2.2, 1.1, 0.9, 1.8])
    fw = np.array([2.0, 1.0, 3.0, 2.0, 1.0, 2.0])

    # 1. Sampling weights (Therneau case-weight Efron + Lin-Wei robust SE)
    fit_pw = so.survival.fit_cox_ph(
        time, event, x, ties="efron", weights=pw, weight_type="sampling", robust=True, tol=1e-13
    )
    assert isinstance(fit_pw, so.survival.CoxPhResult)
    assert fit_pw.weight_kind == "sampling"
    assert fit_pw.n_active == 6
    assert math.isclose(float(fit_pw.coef[0]), -0.052077997226768, rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(float(fit_pw.se[0]), 0.439358441358536, rel_tol=1e-11, abs_tol=1e-12)
    assert math.isclose(
        math.sqrt(float(fit_pw.vcov()[0, 0])), float(fit_pw.se[0]), rel_tol=1e-14, abs_tol=1e-14
    )

    # Positive scale invariance: w -> 7.5 * w
    fit_pw_scaled = so.survival.fit_cox_ph(
        time,
        event,
        x,
        ties="efron",
        weights=7.5 * pw,
        weight_type="sampling",
        robust=True,
        tol=1e-13,
    )
    np.testing.assert_allclose(fit_pw_scaled.coef, fit_pw.coef, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(fit_pw_scaled.vcov(), fit_pw.vcov(), rtol=1e-13, atol=1e-14)

    # Zero-weight dead-row padding invariance
    fit_pw_pad = so.survival.fit_cox_ph(
        np.append(time, 1.0),
        np.append(event, 1.0),
        np.vstack([x, [[1e6]]]),
        ties="efron",
        weights=np.append(pw, 0.0),
        weight_type="sampling",
        robust=True,
        tol=1e-13,
    )
    assert fit_pw_pad.n_obs == 7 and fit_pw_pad.n_active == 6
    np.testing.assert_allclose(fit_pw_pad.coef, fit_pw.coef, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(fit_pw_pad.se, fit_pw.se, rtol=1e-13, atol=1e-14)

    # 2. Frequency weights (exact row-replication Efron, M_{t=3}=4, N_f=11)
    fit_fw = so.survival.fit_cox_ph(
        time, event, x, ties="efron", weights=fw, weight_type="frequency", robust=True, tol=1e-13
    )
    assert fit_fw.weight_kind == "frequency"
    assert fit_fw.n_eff == 11.0
    assert math.isclose(float(fit_fw.coef[0]), -0.196920892685325, rel_tol=1e-9, abs_tol=1e-10)
    assert math.isclose(float(fit_fw.naive_se[0]), 0.537598053932796, rel_tol=1e-9, abs_tol=1e-10)
    assert math.isclose(float(fit_fw.se[0]), 0.340870981802845, rel_tol=1e-9, abs_tol=1e-10)

    # Exact row-replication identity vs expanded uniform fit
    idx = np.repeat(np.arange(len(time)), fw.astype(int))
    fit_exp = so.survival.fit_cox_ph(
        time[idx], event[idx], x[idx], ties="efron", robust=True, tol=1e-13
    )
    np.testing.assert_allclose(fit_fw.coef, fit_exp.coef, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fit_fw.naive_se, fit_exp.naive_se, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(fit_fw.se, fit_exp.se, rtol=1e-13, atol=1e-13)

    if HAS_R_SURVIVAL:
        r_out = _run_r_json(
            """
library(survival)
t <- c(2,3,3,5,7,9); s <- c(1,1,1,0,1,1); x <- c(0.2,1.1,-0.5,0.8,1.5,-0.2)
pw <- c(1.5,0.7,2.2,1.1,0.9,1.8); fw <- c(2,1,3,2,1,2); idx <- rep(1:6, fw)
cpw <- coxph(Surv(t, s) ~ x, weights = pw, ties = "efron", robust = TRUE, control = coxph.control(eps = 1e-13, toler.chol = 1e-14))
cfw <- coxph(Surv(t[idx], s[idx]) ~ x[idx], ties = "efron", robust = TRUE, control = coxph.control(eps = 1e-13, toler.chol = 1e-14))
cat(sprintf(
  '{"pw_coef":%.16g,"pw_se":%.16g,"fw_coef":%.16g,"fw_naive":%.16g,"fw_rob":%.16g}\\n',
  coef(cpw), sqrt(cpw$var), coef(cfw), sqrt(cfw$naive.var), sqrt(cfw$var)
))
"""
        )
        assert math.isclose(float(fit_pw.coef[0]), r_out["pw_coef"], rel_tol=1e-11, abs_tol=1e-12)
        assert math.isclose(float(fit_pw.se[0]), r_out["pw_se"], rel_tol=1e-11, abs_tol=1e-12)
        assert math.isclose(float(fit_fw.coef[0]), r_out["fw_coef"], rel_tol=1e-11, abs_tol=1e-12)
        assert math.isclose(
            float(fit_fw.naive_se[0]), r_out["fw_naive"], rel_tol=1e-11, abs_tol=1e-12
        )
        assert math.isclose(float(fit_fw.se[0]), r_out["fw_rob"], rel_tol=1e-11, abs_tol=1e-12)


def test_nonparametric_fh_km_rmst_sampling_ij_vs_r() -> None:
    """Verify FlemingHarrington & KaplanMeier RMST Sampling IJ variance vs live R survfit(robust=TRUE)."""
    time = np.array([2.0, 3.0, 3.0, 5.0, 5.0, 7.0, 9.0, 11.0])
    event = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    pw = np.array([1.5, 0.7, 2.2, 1.3, 0.8, 1.1, 0.9, 1.8])
    tau = 8.0

    km = so.survival.kaplan_meier(time, event, weights=pw, weight_type="sampling", rmst_tau=tau)
    km_scaled = so.survival.kaplan_meier(
        time, event, weights=8.0 * pw, weight_type="sampling", rmst_tau=tau
    )
    assert km["weight_kind"] == "sampling"
    np.testing.assert_allclose(km["survival"], km_scaled["survival"], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(km["std_err"], km_scaled["std_err"], rtol=1e-14, atol=1e-15)
    assert math.isclose(km["rmst"]["rmst"], km_scaled["rmst"]["rmst"], rel_tol=1e-14, abs_tol=1e-15)
    assert math.isclose(
        km["rmst"]["std_err"], km_scaled["rmst"]["std_err"], rel_tol=1e-14, abs_tol=1e-15
    )

    fh = so.survival.fleming_harrington(time, event, weights=pw, weight_type="sampling")
    fh_scaled = so.survival.fleming_harrington(
        time, event, weights=7.5 * pw, weight_type="sampling"
    )
    assert fh["weight_kind"] == "sampling"
    np.testing.assert_allclose(fh["cum_hazard"], fh_scaled["cum_hazard"], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(fh["std_err"], fh_scaled["std_err"], rtol=1e-13, atol=1e-14)

    na = so.survival.nelson_aalen(time, event, weights=pw, weight_type="sampling")
    assert na["weight_kind"] == "sampling"
    assert np.all(np.isfinite(na["std_err"]))

    if HAS_R_SURVIVAL:
        r_out = _run_r_json(
            """
library(survival)
t <- c(2,3,3,5,5,7,9,11); s <- c(1,1,1,1,0,1,0,1)
pw <- c(1.5,0.7,2.2,1.3,0.8,1.1,0.9,1.8)
km <- survfit(Surv(t, s) ~ 1, weights = pw, robust = TRUE, influence = TRUE)
km_rmst <- summary(km, rmean = 8.0)$table
t_next <- c(km$time[-1], 8.0)
dt <- pmax(0, pmin(t_next, 8.0) - pmin(km$time, 8.0))
rmst_ij_se <- sqrt(sum(as.vector(km$influence.surv %*% dt)^2))
fh <- survfit(Surv(t, s) ~ 1, weights = pw, robust = TRUE, stype = 2, ctype = 2)
na <- survfit(Surv(t, s) ~ 1, weights = pw, robust = TRUE, stype = 2, ctype = 1)
cat(sprintf(
  '{"km_surv":[%s],"km_se":[%s],"rmst":%.16g,"rmst_ij_se":%.16g,"fh_ch":[%s],"fh_se":[%s],"na_ch":[%s],"na_se":[%s]}\\n',
  paste(sprintf("%.16g", km$surv), collapse=","),
  paste(sprintf("%.16g", km$std.err), collapse=","),
  unname(km_rmst["rmean"]),
  rmst_ij_se,
  paste(sprintf("%.16g", fh$cumhaz), collapse=","),
  paste(sprintf("%.16g", fh$std.chaz), collapse=","),
  paste(sprintf("%.16g", na$cumhaz), collapse=","),
  paste(sprintf("%.16g", na$std.chaz), collapse=",")
))
"""
        )
        np.testing.assert_allclose(km["survival"], r_out["km_surv"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(km["std_err"], r_out["km_se"], rtol=1e-12, atol=1e-13)
        assert math.isclose(km["rmst"]["rmst"], r_out["rmst"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(
            km["rmst"]["std_err"], r_out["rmst_ij_se"], rel_tol=1e-13, abs_tol=1e-14
        )
        np.testing.assert_allclose(fh["cum_hazard"], r_out["fh_ch"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(fh["std_err"], r_out["fh_se"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(na["cum_hazard"], r_out["na_ch"], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(na["std_err"], r_out["na_se"], rtol=1e-12, atol=1e-13)


def test_weighted_pca_vs_expanded_sklearn_and_missing_omit() -> None:
    """Verify weighted PcaResult (Frequency vs expanded sklearn.PCA, Analytic scale invariance, Omit)."""
    rng = np.random.default_rng(202612)
    x = rng.standard_normal((25, 4)) + np.array([1.0, -2.0, 0.5, 3.0])
    fw = np.array([1, 2, 3, 1, 2] * 5, dtype=np.float64)
    aw = 0.5 + rng.uniform(size=25)

    pca_fw = so.multivar.fit_pca(x, n_components=3, weights=fw, weight_type="frequency")
    assert isinstance(pca_fw, so.multivar.PcaResult)
    assert pca_fw.weight_kind == "frequency"
    assert pca_fw.n_eff == float(np.sum(fw))

    x_exp = np.repeat(x, fw.astype(int), axis=0)
    sk = PCA(n_components=3, svd_solver="full").fit(x_exp)
    np.testing.assert_allclose(
        pca_fw.explained_variance, sk.explained_variance_, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        pca_fw.explained_variance_ratio, sk.explained_variance_ratio_, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(pca_fw.transform(x), pca_fw.scores, rtol=1e-12, atol=1e-12)

    # Analytic scale invariance w -> 7.5 * w
    pca_aw1 = so.multivar.fit_pca(x, n_components=3, scale=True, weights=aw, weight_type="analytic")
    pca_aw2 = so.multivar.fit_pca(
        x, n_components=3, scale=True, weights=7.5 * aw, weight_type="analytic"
    )
    np.testing.assert_allclose(pca_aw1.explained_variance, pca_aw2.explained_variance, rtol=1e-13)
    np.testing.assert_allclose(pca_aw1.scores, pca_aw2.scores, rtol=1e-13, atol=1e-13)

    # MissingPolicy::Omit drops NaN rows cleanly
    x_nan = x.copy()
    x_nan[2, 1] = np.nan
    pca_om = so.multivar.fit_pca(
        x_nan, n_components=3, weights=aw, weight_type="analytic", missing="omit"
    )
    assert pca_om.n_obs == 24 and pca_om.n_obs_raw == 25
    assert pca_om.kept_rows is not None and len(pca_om.kept_rows) == 24


def test_weighted_mean_estimate_hc0_cr0_vs_statsmodels_and_bool_refusal() -> None:
    """Verify statoxide.infer.weighted_mean_estimate HC0/CR0 vs statsmodels.WLS & PyBool refusal."""
    rng = np.random.default_rng(7788)
    n = 120
    ids = np.arange(1, n + 1, dtype=np.int64)
    clusters = (np.arange(n, dtype=np.int64) // 6).astype(np.int64)
    y = 4.2 + 0.5 * (clusters % 5) + rng.standard_normal(n)
    w = 0.4 + 2.5 * rng.uniform(size=n)

    samp = so.infer.sample_from_ids(ids, cluster_ids=clusters)
    est = so.infer.weighted_mean_estimate(samp, y, weights=w, weight_type="sampling")
    est_scaled = so.infer.weighted_mean_estimate(samp, y, weights=7.5 * w, weight_type="sampling")
    assert isinstance(est, so.infer.Estimate)

    inf_hc0 = est.infer(vcov="hc0")
    inf_cr0 = est.infer(vcov="cr0")
    assert math.isclose(est.value, est_scaled.value, rel_tol=1e-13, abs_tol=1e-14)
    assert math.isclose(
        inf_hc0.std_error, est_scaled.infer(vcov="hc0").std_error, rel_tol=1e-13, abs_tol=1e-14
    )
    assert math.isclose(
        inf_cr0.std_error, est_scaled.infer(vcov="cr0").std_error, rel_tol=1e-13, abs_tol=1e-14
    )

    # Exact parity vs statsmodels WLS intercept-only HC0 & cluster (use_correction=False)
    ones = np.ones((n, 1), dtype=np.float64)
    m_sm = sm.WLS(y, ones, weights=w)
    r_hc0 = m_sm.fit(cov_type="HC0")
    r_cr0 = m_sm.fit(cov_type="cluster", cov_kwds={"groups": clusters, "use_correction": False})
    assert math.isclose(est.value, float(r_hc0.params[0]), rel_tol=1e-12, abs_tol=1e-13)
    assert math.isclose(inf_hc0.std_error, float(r_hc0.bse[0]), rel_tol=1e-12, abs_tol=1e-13)
    assert math.isclose(inf_cr0.std_error, float(r_cr0.bse[0]), rel_tol=1e-12, abs_tol=1e-13)

    # MissingPolicy::Omit drops NaN rows
    y_nan = y.copy()
    y_nan[3] = np.nan
    est_om = so.infer.weighted_mean_estimate(
        samp, y_nan, weights=w, weight_type="sampling", missing="omit"
    )
    assert est_om.support_len == n - 1

    # Strict bool / np.bool_ rejection
    with pytest.raises((so.StatOxideError, TypeError, ValueError)):
        so.infer.weighted_mean_estimate(
            samp, np.ones(n, dtype=bool), weights=w, weight_type="sampling"
        )
    with pytest.raises((so.StatOxideError, TypeError, ValueError)):
        so.infer.weighted_mean_estimate(
            samp, y, weights=np.ones(n, dtype=bool), weight_type="sampling"
        )
    # Frequency refusal
    with pytest.raises(so.StatOxideError):
        so.infer.weighted_mean_estimate(samp, y, weights=np.ones(n), weight_type="frequency")


def test_etable_cross_domain_ols_cox_aft_and_predictor_only_predict() -> None:
    """Verify fit_aft_formula vs lifelines, etable([ols, cox, aft]), and predictor-only predict()."""
    rng = np.random.default_rng(9090)
    n = 180
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    grp = np.where(np.arange(n) % 2 == 0, "A", "B")
    y_lin = 1.5 + 0.8 * x1 - 0.5 * x2 + 0.4 * (grp == "B") + 0.4 * rng.standard_normal(n)
    t_surv = np.exp(1.2 + 0.35 * x1 - 0.25 * x2 + 0.2 * (grp == "B")) * (
        rng.exponential(1.0, size=n) ** 0.7
    )
    e_surv = (rng.uniform(size=n) < 0.8).astype(np.float64)
    df = pd.DataFrame({"y": y_lin, "T": t_surv, "E": e_surv, "x1": x1, "x2": x2, "grp": grp})

    ols = so.reg.fit_ols_formula("y ~ x1 + x2 + grp", df)
    cox = so.survival.fit_cox_ph_formula("x1 + x2 + grp", df, time_col="T", event_col="E")
    aft = so.survival.fit_aft_formula(
        "x1 + x2 + grp", df, time_col="T", event_col="E", family="weibull"
    )
    assert isinstance(cox, so.survival.CoxPhResult)
    assert isinstance(aft, so.survival.AftResult)

    # Compare fit_aft_formula vs lifelines WeibullAFTFitter
    df_ll = pd.DataFrame(
        {"T": t_surv, "E": e_surv, "x1": x1, "x2": x2, "grp_B": (grp == "B").astype(float)}
    )
    ll_aft = WeibullAFTFitter().fit(df_ll, duration_col="T", event_col="E")
    assert math.isclose(
        float(aft.intercept),
        float(ll_aft.params_.loc[("lambda_", "Intercept")]),
        rel_tol=1e-4,
        abs_tol=1e-4,
    )
    np.testing.assert_allclose(
        aft.coef,
        [
            float(ll_aft.params_.loc[("lambda_", "x1")]),
            float(ll_aft.params_.loc[("lambda_", "x2")]),
            float(ll_aft.params_.loc[("lambda_", "grp_B")]),
        ],
        rtol=1e-4,
        atol=1e-4,
    )

    # Cross-domain publication table: etable([ols, cox, aft]) across all 5 formats
    for fmt in ("console", "markdown", "latex", "html", "typst"):
        tbl_str = so.etable([ols, cox, aft], names=["OLS", "Cox PH", "Weibull AFT"], fmt=fmt)
        assert "OLS" in tbl_str and "Cox PH" in tbl_str and "Weibull AFT" in tbl_str
        assert "x1" in tbl_str and "x2" in tbl_str

    # Predictor-only `.predict(df_new)`: tolerates unused NaN & unseen categorical columns,
    # while strictly refusing NaN in predictor columns (MissingPolicy::Raise).
    df_new = pd.DataFrame(
        {
            "x1": [0.0, 1.0, -1.0],
            "x2": [0.5, -0.5, 0.2],
            "grp": ["A", "B", "A"],
            "unused_nan": [np.nan, np.nan, np.nan],
            "unused_cat": ["UNSEEN_1", "UNSEEN_2", "UNSEEN_3"],
        }
    )
    cox_risk = cox.predict(df_new, kind="risk")
    cox_lp = cox.predict(df_new, kind="lp")
    cox_surv = cox.predict(df_new, kind="survival", times=[1.0, 2.0, 4.0])
    assert cox_risk.shape == (3,) and np.all(cox_risk > 0.0)
    assert cox_lp.shape == (3,) and np.all(np.isfinite(cox_lp))
    assert cox_surv.shape == (3, 3) and np.all((cox_surv >= 0.0) & (cox_surv <= 1.0))

    aft_med = aft.predict(df_new, kind="median")
    aft_mean = aft.predict(df_new, kind="mean")
    aft_lp = aft.predict(df_new, kind="lp")
    assert aft_med.shape == (3,) and np.all(aft_med > 0.0)
    assert len(aft_mean) == 3 and all(v is not None and v > 0.0 for v in aft_mean)
    assert aft_lp.shape == (3,) and np.all(np.isfinite(aft_lp))

    # Strict NaN refusal in predictor column
    df_bad = df_new.copy()
    df_bad.loc[1, "x1"] = np.nan
    with pytest.raises(so.StatOxideError):
        cox.predict(df_bad, kind="risk")
    with pytest.raises(so.StatOxideError):
        aft.predict(df_bad, kind="median")


def test_all_7_rich_handles_surface_and_zero_getitem_shim() -> None:
    """Verify isinstance, summary/tidy/glance/to_polars/to_pandas/to_dict, and no __getitem__ on all 7 handles."""
    rng = np.random.default_rng(31415)

    # Survival: CoxPhResult & AftResult
    n_s = 80
    xs = rng.standard_normal((n_s, 2))
    ts = np.exp(1.0 + 0.3 * xs[:, 0]) * rng.exponential(1.0, size=n_s)
    es = (rng.uniform(size=n_s) < 0.8).astype(float)
    cox = so.survival.fit_cox_ph(ts, es, xs)
    aft = so.survival.fit_aft(ts, es, xs, family="weibull")
    assert isinstance(cox, so.survival.CoxPhResult)
    assert isinstance(aft, so.survival.AftResult)
    assert cox.vcov().shape == (2, 2)
    assert cox.confint(0.95).shape == (2, 2)
    assert aft.vcov().shape == (4, 4)
    assert aft.confint(0.95).shape == (4, 2)

    # TSA: ArimaResult, GarchResult, VarResult
    t_len = 160
    ar1 = np.zeros(t_len)
    for t in range(1, t_len):
        ar1[t] = 0.55 * ar1[t - 1] + 0.5 * rng.standard_normal()
    arima = so.tsa.fit_arima(ar1, order=(1, 0, 0), forecast_steps=4)
    assert isinstance(arima, so.tsa.ArimaResult)
    fc_direct = arima.forecast(steps=6, alpha=0.05)
    assert fc_direct["mean"].shape == (6,)

    garch = so.tsa.fit_garch(ar1, vol="garch", p=1, q=1, dist="normal", forecast_steps=3)
    assert isinstance(garch, so.tsa.GarchResult)

    y_var = np.zeros((t_len, 2))
    for t in range(1, t_len):
        y_var[t, 0] = 0.4 * y_var[t - 1, 0] + 0.3 * rng.standard_normal()
        y_var[t, 1] = 0.2 * y_var[t - 1, 0] + 0.4 * y_var[t - 1, 1] + 0.3 * rng.standard_normal()
    vfit = so.tsa.fit_var(y_var, lags=1, forecast_steps=3)
    assert isinstance(vfit, so.tsa.VarResult)

    # Multivar: PcaResult & SemResult
    xm = rng.standard_normal((120, 4))
    pca = so.multivar.fit_pca(xm, n_components=2)
    assert isinstance(pca, so.multivar.PcaResult)
    assert pca.transform(xm[:5]).shape == (5, 2)

    f_lat = rng.standard_normal(120)
    sem_df = pd.DataFrame(
        {
            "x1": 1.0 * f_lat + 0.5 * rng.standard_normal(120),
            "x2": 0.9 * f_lat + 0.5 * rng.standard_normal(120),
            "x3": 0.8 * f_lat + 0.5 * rng.standard_normal(120),
        }
    )
    sem = so.multivar.fit_sem("F =~ x1 + x2 + x3", data=sem_df)
    assert isinstance(sem, so.multivar.SemResult)

    # Common rich-handle protocol across all 7 handles (strictly ZERO __getitem__ shim!)
    for handle in (cox, aft, arima, garch, vfit, pca, sem):
        summ = handle.summary()
        assert isinstance(summ, so.SummaryTable)
        assert len(str(handle)) > 10 and len(repr(handle)) > 10
        assert isinstance(handle.tidy(), dict)
        assert isinstance(handle.glance(), dict)
        assert isinstance(handle.to_dict(), dict)
        df_pl = handle.to_polars()
        df_pd = handle.to_pandas()
        assert isinstance(df_pl, pl.DataFrame) and df_pl.height > 0
        assert isinstance(df_pd, pd.DataFrame) and len(df_pd) > 0
        with pytest.raises(TypeError):
            _ = handle["n_obs"]  # type: ignore[index]


def test_adr005_mandatory_refusals_survival_multivar_infer() -> None:
    """Verify all mandatory ADR-005 refusal contracts across survival, multivar, and infer."""
    time = np.array([2.0, 3.0, 3.0, 5.0, 7.0, 9.0])
    event = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    x = np.array([[0.2], [1.1], [-0.5], [0.8], [1.5], [-0.2]])
    pw = np.array([1.5, 0.7, 2.2, 1.1, 0.9, 1.8])

    # 1. Sampling + robust=False MUST fail on Cox & AFT; Sampling MUST fail on cox_zph_test
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(time, event, x, weights=pw, weight_type="sampling", robust=False)
    with pytest.raises(so.StatOxideError):
        so.survival.fit_aft(
            time, event, x, family="weibull", weights=pw, weight_type="sampling", robust=False
        )
    with pytest.raises(so.StatOxideError):
        so.survival.cox_zph_test(time, event, x, weights=pw, weight_type="sampling")

    # 2. Exact ties + non-unit weights MUST fail on Cox
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(time, event, x, ties="exact", weights=pw, weight_type="analytic")

    # 3. Fractional Frequency weights MUST fail (zero-tolerance integer rule)
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(
            time,
            event,
            x,
            weights=np.array([1.0, 1.5, 2.0, 1.0, 1.0, 1.0]),
            weight_type="frequency",
        )
    with pytest.raises(so.StatOxideError):
        so.multivar.fit_pca(
            np.column_stack([x, time]),
            weights=np.array([1.0, 1.0 + 1e-9, 2.0, 1.0, 1.0, 1.0]),
            weight_type="frequency",
        )

    # 4. ±Inf MUST fail even under missing="omit"
    t_inf = time.copy()
    t_inf[0] = np.inf
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(t_inf, event, x, missing="omit")
    with pytest.raises(so.StatOxideError):
        so.survival.kaplan_meier(t_inf, event, missing="omit")
    x_inf = np.column_stack([x, time])
    x_inf[0, 0] = -np.inf
    with pytest.raises(so.StatOxideError):
        so.multivar.fit_pca(x_inf, missing="omit")
    samp = so.infer.sample_from_ids(np.arange(1, 7, dtype=np.int64))
    with pytest.raises(so.StatOxideError):
        so.infer.weighted_mean_estimate(
            samp, t_inf, weights=pw, weight_type="sampling", missing="omit"
        )

    # 5. MissingPolicy::Propagate MUST fail on estimators
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(time, event, x, missing="propagate")
    with pytest.raises(so.StatOxideError):
        so.survival.fit_aft(time, event, x, missing="propagate")
    with pytest.raises(so.StatOxideError):
        so.survival.kaplan_meier(time, event, missing="propagate")
    with pytest.raises(so.StatOxideError):
        so.survival.fleming_harrington(time, event, missing="propagate")
    with pytest.raises(so.StatOxideError):
        so.multivar.fit_pca(np.column_stack([x, time]), missing="propagate")
    with pytest.raises(so.StatOxideError):
        so.infer.weighted_mean_estimate(
            samp, time, weights=pw, weight_type="sampling", missing="propagate"
        )

    # 6. All-zero retained weights after missing="omit" MUST fail
    x_nan = np.array([[0.2], [1.1], [np.nan]])
    w_zero_after_omit = np.array([0.0, 0.0, 5.0])
    with pytest.raises(so.StatOxideError):
        so.survival.fit_cox_ph(
            np.array([2.0, 3.0, 4.0]),
            np.array([1.0, 1.0, 1.0]),
            x_nan,
            weights=w_zero_after_omit,
            weight_type="analytic",
            missing="omit",
        )


def test_polars_dataframe_predict_and_matrix_rejection_s1() -> None:
    """S1 regression: Polars DataFrame must route through FormulaEncoding (never transpose!)
    on predict() / predict_x=, and matrix-only entry points must reject DataFrames with TypeError."""
    rng = np.random.default_rng(20260401)
    n = 120
    x1 = np.exp(0.4 * rng.standard_normal(n))
    x2 = rng.standard_normal(n)
    y = 1.2 + 0.7 * np.log(x1) - 0.5 * x2 + 0.25 * rng.standard_normal(n)
    t = np.exp(1.1 + 0.4 * np.log(x1) - 0.3 * x2) * rng.exponential(1.0, size=n)
    e = (rng.uniform(size=n) < 0.85).astype(float)

    df_train_pd = pd.DataFrame({"y": y, "t": t, "e": e, "x1": x1, "x2": x2})
    df_train_pl = pl.from_pandas(df_train_pd)

    # Deliberately reordered columns + extra unused response/time/event columns + non-square (2 rows != 4 cols)
    df_new_pd = pd.DataFrame(
        {
            "x2": [0.4, -0.8],
            "unused_col": [np.nan, 99.0],
            "x1": [1.5, 2.7],
            "t": [np.nan, np.nan],
        }
    )
    df_new_pl = pl.from_pandas(df_new_pd)
    # Also test exact square n_rows == n_cols (2x2) where silent transpose previously produced valid-looking wrong numbers!
    df_sq_pd = pd.DataFrame({"x2": [0.4, -0.8], "x1": [1.5, 2.7]})
    df_sq_pl = pl.from_pandas(df_sq_pd)

    # 1. CoxPhResult.predict(pl.DataFrame) & fit_cox_ph_formula(..., predict_x=pl.DataFrame)
    cox_pd = so.survival.fit_cox_ph_formula(
        "log(x1) + x2", df_train_pd, time_col="t", event_col="e"
    )
    cox_pl = so.survival.fit_cox_ph_formula(
        "log(x1) + x2",
        df_train_pl,
        time_col="t",
        event_col="e",
        predict_x=df_new_pl,
        predict_times=[1.0, 3.0],
    )
    np.testing.assert_allclose(
        cox_pl.predict(df_new_pl, kind="risk"),
        cox_pd.predict(df_new_pd, kind="risk"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        cox_pl.predict(df_sq_pl, kind="lp"),
        cox_pd.predict(df_sq_pd, kind="lp"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        cox_pl.predicted_partial_hazard,
        cox_pd.predict(df_new_pd, kind="risk"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        cox_pl.predicted_linear_predictor,
        cox_pd.predict(df_new_pd, kind="lp"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        cox_pl.predicted_survival,
        cox_pd.predict(df_new_pd, kind="survival", times=[1.0, 3.0]),
        rtol=1e-13,
        atol=1e-13,
    )

    # 2. AftResult.predict(pl.DataFrame) & fit_aft_formula(..., predict_x=pl.DataFrame)
    aft_pd = so.survival.fit_aft_formula(
        "log(x1) + x2", df_train_pd, time_col="t", event_col="e", family="weibull"
    )
    aft_pl = so.survival.fit_aft_formula(
        "log(x1) + x2",
        df_train_pl,
        time_col="t",
        event_col="e",
        family="weibull",
        predict_x=df_new_pl,
        predict_times=[1.0, 3.0],
    )
    np.testing.assert_allclose(
        aft_pl.predict(df_new_pl, kind="median"),
        aft_pd.predict(df_new_pd, kind="median"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        aft_pl.predict(df_sq_pl, kind="lp"),
        aft_pd.predict(df_sq_pd, kind="lp"),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        aft_pl.predicted_median, aft_pd.predict(df_new_pd, kind="median"), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        aft_pl.predicted_survival,
        aft_pd.predict(df_new_pd, kind="survival", times=[1.0, 3.0]),
        rtol=1e-13,
        atol=1e-13,
    )

    # 3. LinearResult.predict(pl.DataFrame) on fit_ols_formula
    ols_pd = so.reg.fit_ols_formula("y ~ log(x1) + x2", df_train_pd)
    ols_pl = so.reg.fit_ols_formula("y ~ log(x1) + x2", df_train_pl)
    np.testing.assert_allclose(
        ols_pl.predict(df_new_pl), ols_pd.predict(df_new_pd), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        ols_pl.predict(df_sq_pl), ols_pd.predict(df_sq_pd), rtol=1e-13, atol=1e-13
    )

    # 4. Matrix-only entry points MUST reject Polars/Pandas DataFrames with TypeError (never transpose!)
    pl_mat = pl.DataFrame({"c1": [1.0, 2.0, 3.0, 4.0], "c2": [0.5, -0.5, 1.0, -1.0]})
    with pytest.raises(TypeError):
        so.multivar.fit_pca(pl_mat)
    pca = so.multivar.fit_pca(np.column_stack([x1, x2]), n_components=2)
    with pytest.raises(TypeError):
        pca.transform(pl_mat)
    with pytest.raises(TypeError):
        pca.inverse_transform(pl_mat)


def test_clustered_cox_aft_etable_vcov_label_and_active_clusters_s2() -> None:
    """S2 regression: clustered CoxPhResult & AftResult must expose active n_clusters
    (excluding dead zero-weight clusters) and report Clustered (not HC0) in etable()."""
    rng = np.random.default_rng(20260402)
    n = 120
    x = rng.standard_normal((n, 2))
    t = np.exp(1.0 + 0.35 * x[:, 0] - 0.25 * x[:, 1]) * rng.exponential(1.0, size=n)
    e = (rng.uniform(size=n) < 0.85).astype(float)
    # 12 clusters (0..11), with cluster 11 given strictly zero weights -> 11 active clusters
    clusters = (np.arange(n, dtype=np.int64) // 10).astype(np.int64)
    w = np.where(clusters == 11, 0.0, 1.0)

    cox_cl = so.survival.fit_cox_ph(t, e, x, weights=w, weight_type="analytic", clusters=clusters)
    aft_cl = so.survival.fit_aft(
        t, e, x, family="weibull", weights=w, weight_type="analytic", clusters=clusters
    )
    cox_hc0 = so.survival.fit_cox_ph(t, e, x, robust=True)
    aft_hc0 = so.survival.fit_aft(t, e, x, family="weibull", robust=True)

    assert cox_cl.n_clusters == 11
    assert aft_cl.n_clusters == 11
    assert cox_cl.glance()["n_clusters"] == 11
    assert aft_cl.glance()["n_clusters"] == 11
    assert cox_cl.to_dict()["n_clusters"] == 11
    assert aft_cl.to_dict()["n_clusters"] == 11
    assert cox_hc0.n_clusters is None
    assert aft_hc0.n_clusters is None

    tbl_cl = so.etable([cox_cl, aft_cl], names=["Cox CL", "AFT CL"])
    assert "Clustered" in tbl_cl
    assert "11" in tbl_cl
    assert "HC0" not in tbl_cl

    tbl_hc0 = so.etable([cox_hc0, aft_hc0], names=["Cox HC0", "AFT HC0"])
    assert "HC0" in tbl_hc0


def test_arima_forecast_respects_alpha_and_exog_when_steps_none_s3() -> None:
    """S3 regression: ArimaResult.forecast(steps=None, alpha=..., exog_future=...) must NOT
    silently return stale cached forecasts when alpha or exog_future differs."""
    rng = np.random.default_rng(20260403)
    n = 160
    exog = rng.standard_normal((n, 1))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + 1.2 * exog[t, 0] + 0.4 * rng.standard_normal()

    ar = so.tsa.fit_arima(y, order=(1, 0, 0), forecast_steps=4, alpha=0.05)
    fc_95 = ar.forecast()
    fc_90 = ar.forecast(alpha=0.10)
    assert math.isclose(fc_95["alpha"], 0.05, abs_tol=1e-15)
    assert math.isclose(fc_90["alpha"], 0.10, abs_tol=1e-15)
    assert np.all((fc_90["upper"] - fc_90["lower"]) < (fc_95["upper"] - fc_95["lower"]))
    with pytest.raises(so.StatOxideError):
        ar.forecast(alpha=float("nan"))

    # SARIMAX with pre-computed exog_future vs new exog_future when steps=None
    exog_f1 = np.full((4, 1), 1.0)
    exog_f2 = np.full((4, 1), -2.5)
    sarimax = so.tsa.fit_arima(
        y, order=(1, 0, 0), exog=exog, forecast_steps=4, exog_future=exog_f1, alpha=0.05
    )
    fc_1 = sarimax.forecast()
    fc_2 = sarimax.forecast(exog_future=exog_f2)
    fc_2_explicit = sarimax.forecast(steps=4, exog_future=exog_f2, alpha=0.05)
    assert not np.allclose(fc_1["mean"], fc_2["mean"])
    np.testing.assert_allclose(fc_2["mean"], fc_2_explicit["mean"], rtol=1e-14, atol=1e-14)


def test_bool_coercion_rejection_and_pca_inverse_transform_2d_s4_m1() -> None:
    """S4 & M1 regression: integer/float params reject bool & np.bool_ with TypeError, and
    PcaResult.inverse_transform strictly requires a 2D array."""
    rng = np.random.default_rng(20260404)
    n = 80
    x = rng.standard_normal((n, 2))
    t = np.exp(1.0 + 0.2 * x[:, 0]) * rng.exponential(1.0, size=n)
    e = (rng.uniform(size=n) < 0.8).astype(float)
    df = pd.DataFrame({"t": t, "e": e, "x1": x[:, 0], "x2": x[:, 1]})
    y_ts = np.zeros(120)
    for i in range(1, 120):
        y_ts[i] = 0.4 * y_ts[i - 1] + 0.5 * rng.standard_normal()
    y_var = rng.standard_normal((120, 2))

    cox = so.survival.fit_cox_ph(t, e, x)
    aft = so.survival.fit_aft(t, e, x, family="weibull")
    ar = so.tsa.fit_arima(y_ts, order=(1, 0, 0), forecast_steps=3)
    vr = so.tsa.fit_var(y_var, lags=1)
    gr = so.tsa.fit_garch(y_ts, vol="garch", p=1, q=1)
    f_lat = rng.standard_normal(100)
    sem_df = pd.DataFrame(
        {
            "x1": f_lat + 0.4 * rng.standard_normal(100),
            "x2": 0.9 * f_lat + 0.4 * rng.standard_normal(100),
            "x3": 0.8 * f_lat + 0.4 * rng.standard_normal(100),
        }
    )
    sem = so.multivar.fit_sem("F =~ x1 + x2 + x3", data=sem_df)

    for bad_bool in (True, np.bool_(True)):
        with pytest.raises(TypeError):
            so.multivar.fit_pca(x, n_components=bad_bool)
        with pytest.raises(TypeError):
            so.multivar.fit_sem("F =~ x1 + x2 + x3", data=sem_df, max_iter=bad_bool)
        with pytest.raises(TypeError):
            so.survival.fit_cox_ph(t, e, x, max_iter=bad_bool)
        with pytest.raises(TypeError):
            so.survival.fit_cox_ph_formula(
                "x1 + x2", df, time_col="t", event_col="e", max_iter=bad_bool
            )
        with pytest.raises(TypeError):
            so.survival.fit_cox_time_varying(np.zeros(n), t, e, x, max_iter=bad_bool)
        with pytest.raises(TypeError):
            so.tsa.fit_arima(y_ts, order=(1, 0, 0), forecast_steps=bad_bool)
        with pytest.raises(TypeError):
            so.tsa.fit_arima(y_ts, order=(bad_bool, 0, 0))
        with pytest.raises(TypeError):
            so.tsa.fit_auto_arima(y_ts, max_p=bad_bool)
        with pytest.raises(TypeError):
            so.tsa.fit_var(y_var, lags=bad_bool)
        with pytest.raises(TypeError):
            so.tsa.fit_garch(y_ts, p=bad_bool)
        with pytest.raises(TypeError):
            cox.confint(level=bad_bool)
        with pytest.raises(TypeError):
            cox.tidy(conf_int=True, level=bad_bool)
        with pytest.raises(TypeError):
            aft.confint(level=bad_bool)
        with pytest.raises(TypeError):
            aft.tidy(conf_int=True, level=bad_bool)
        with pytest.raises(TypeError):
            ar.forecast(steps=2, alpha=bad_bool)
        with pytest.raises(TypeError):
            ar.tidy(conf_int=True, level=bad_bool)
        with pytest.raises(TypeError):
            vr.tidy(conf_int=True, level=bad_bool)
        with pytest.raises(TypeError):
            gr.tidy(conf_int=True, level=bad_bool)
        with pytest.raises(TypeError):
            sem.tidy(conf_int=True, level=bad_bool)

    # M1: PcaResult.inverse_transform strictly requires a 2D array (rejects 1D vector)
    pca_1d = so.multivar.fit_pca(x, n_components=1)
    with pytest.raises(TypeError):
        pca_1d.inverse_transform(np.array([1.0, 2.0]))
    assert pca_1d.inverse_transform(np.array([[1.0], [2.0]])).shape == (2, 2)
